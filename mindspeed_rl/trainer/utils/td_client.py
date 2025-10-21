# td_client.py
import logging
import pickle
import time
import threading
from typing import Dict, List, Union, Optional, Tuple
import zmq
import ray

import torch
from torch import Tensor

from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.metrics import Metric
from mindspeed_rl.trainer.utils.td_utils import deserialize_tensor_lists, trans_data_dict_to_experience, serialize_tensor_lists, padding_experience_for_dp
from mindspeed_rl.utils.pad_process import padding_dict_to_tensor_dict, remove_padding_tensor_dict_to_dict



DEFAULT_TOPIC = "default_topic"


class TensorDockClient:
    def __init__(self, manager_handle):
        """
        Initialize the client interface.
        - manager_handle: A Ray actor handle for TD_MGR.
        """
        self.manager = manager_handle
        # Each client will have its own ZMQ context and can reuse sockets.
        self.zmq_context = zmq.Context.instance()
        self.sockets: Dict[str, zmq.Socket] = {}  # cache Dealer sockets per endpoint
        # Per-thread storage for ZMQ sockets to ensure thread-safety.
        # ZeroMQ sockets are not thread-safe; each thread must use its own sockets.
        self._local = threading.local()
        self.logger = Loggers(self.__class__.__name__)
        self._dapo_running: Optional[bool] = None

    def _get_socket(self, endpoint: str) -> zmq.Socket:
        """Get or create a Dealer socket connected to the given endpoint."""
        # Use thread-local sockets because ZeroMQ sockets are not thread-safe.
        if not hasattr(self._local, "sockets"):
            self._local.sockets = {}
        tl_sockets: Dict[str, zmq.Socket] = self._local.sockets
        if endpoint in tl_sockets:
            return tl_sockets[endpoint]
        sock = self.zmq_context.socket(zmq.DEALER)
        sock.connect(endpoint)
        tl_sockets[endpoint] = sock
        return sock
    
    def close_socket(self, endpoint: str) -> None:
        """Close the socket for the given endpoint."""
        if hasattr(self._local, "sockets"):
            tl_sockets: Dict[str, zmq.Socket] = self._local.sockets
            if endpoint in tl_sockets:
                sock = tl_sockets.pop(endpoint)
                sock.close()
    
    def close_all_sockets(self) -> None:
        """Close all thread-local sockets."""
        if hasattr(self._local, "sockets"):
            tl_sockets: Dict[str, zmq.Socket] = self._local.sockets
            for sock in tl_sockets.values():
                sock.close()
            self._local.sockets.clear()
    

    def is_running_dapo(self) -> bool:
        if self._dapo_running is not None:
            return self._dapo_running
        self._dapo_running = ray.get(self.manager.is_running_dapo.remote())
        return self._dapo_running

    def add_topic(
        self,
        prompts_num: int,
        n_samples_per_prompt: int,
        experience_columns: List[str],
        experience_consumers: List[str],
        timeout: float = 5.0,
        metrics: Metric = None,
        topic: str = DEFAULT_TOPIC,
        max_age: int = 1,
        GBS_train: int = 0,
    ) -> None:
        """
        Register a topic on the manager and provision per-shard storage.
        - Pure schema setup; no data is inserted here.
        - Raises if the topic already exists.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        if not topic:
            raise ValueError("Topic must be non-empty")
        ray.get(self.manager.add_topic.remote(
            topic, prompts_num, n_samples_per_prompt, experience_columns, experience_consumers, timeout=timeout, metrics=metrics, max_age=max_age, GBS_train=GBS_train
        ))
        self.logger.info(
            f"TD_Client: Created topic '{topic}' with prompts_num={prompts_num}, "
            f"n_samples_per_prompt={n_samples_per_prompt}, "
            f"experience_columns={experience_columns}, "
            f"experience_consumers={experience_consumers}"
        )

    def delete_topic(self, topic: str = DEFAULT_TOPIC) -> None:
        """
        Delete the specified topic, including tables on the manager and all shards.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.delete_topic.remote(topic))
        self.logger.info(f"TD_Client: Deleted topic '{topic}'")

    def clear_topic(self, topic: str = DEFAULT_TOPIC):
        """Clear data the specified topic across all shards, and reset its manager-side states."""
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.clear_topic.remote(topic))
        self.logger.info(f"TD_Client: Cleared data for topic '{topic}'.")

    def refine_topic_for_partial_rollout(self, topic: str = DEFAULT_TOPIC):
        """Clears trained experiences and reorders remaining data for the partial rollout"""
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.refine_topic_for_partial_rollout.remote(topic))
        self.logger.info(f"TD_Client: Refined data for topic '{topic}'.")

    def clear_and_resize_topic(self, prompts_num: int, n_samples_per_prompt: int, topic: str = DEFAULT_TOPIC) -> None:
        """
        Clear and resize the specified topic. Other parameters (column names, consumers, metrics) are preserved.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.resize_topic.remote(
            topic, prompts_num, n_samples_per_prompt
        ))
        self.logger.info(
            f"TD_Client: Resized topic '{topic}' to prompts_num={prompts_num}, "
            f"n_samples_per_prompt={n_samples_per_prompt}"
        )

    def register_consumer_columns_mapping(self, columns_dict: Dict[str, List[str]], topic=DEFAULT_TOPIC) -> None:
        ray.get(self.manager.register_consumer_columns_mapping.remote(columns_dict, topic))

    def put_experience(
        self,
        data_dict: Dict[str, Union[Tensor, List[Tensor]]],
        indexes: List[int],
        unpad: bool = True,
        topic: str = DEFAULT_TOPIC,
        data_status: str = "ready",
    ) -> None:
        """
        Store experience data (e.g., model outputs, rewards) in TD.

        Args:
            data_dict: Mapping from column names to either:
                - a padded Tensor of shape (batch_size, ...), or
                - a List of Tensors for each example.
            indexes: Global indexes for each example, [0, prompt_num*n_samples_per_prompt).
        """
        start_time = time.perf_counter()
        if topic is None:
            topic = DEFAULT_TOPIC
        if not indexes:
            raise ValueError("No indexes provided for put_experience")
        
        # 1. Remove padding
        if(unpad):
            data_dict = remove_padding_tensor_dict_to_dict(data_dict)

        # 2. Transform into column names and per-example tensors
        columns, experience_list = trans_data_dict_to_experience(data_dict)

        # 3. Determine TD_DATA shard(s) and group indexes
        targets: Dict[str, List[int]] = ray.get(
            self.manager.get_shard_for_indexes.remote(topic, indexes)
        )

        # 4. Send each shard its subset
        #    Build a position map for slicing experience_list
        pos_map = {idx: pos for pos, idx in enumerate(indexes)}
        for endpoint, idx_subset in targets.items():
            sock = self._get_socket(endpoint)

            # slice the per-column lists for this shard's indexes
            sub_experience = [
                [col_vals[pos_map[i]] for i in idx_subset]
                for col_vals in experience_list
            ]

            # pre-serialize tensors to bytes to avoid pickle's high overhead on raw tensors
            sub_experience_bytes = serialize_tensor_lists(sub_experience)

            payload = {
                "topic": topic,
                "experience_columns": columns,
                "experience_bytes": sub_experience_bytes,
                "indexes": idx_subset,
                "data_status": data_status,
            }
            pickled_payload = pickle.dumps(payload)

            sock.send_multipart([b"PUT", pickled_payload])
            reply = sock.recv_multipart()
            if not (reply and reply[0] == b"ACK"):
                err = reply[0].decode() if reply else "No reply"
                raise RuntimeError(f"Failed to put experience to shard {endpoint}: {err}")

        total_elapsed = time.perf_counter() - start_time
        ray.get(self.manager.accumulate_timing.remote("put", float(total_elapsed)))

    def get_experience(
        self,
        consumer: str,
        experience_columns: List[str] = None,
        experience_count: int = None,
        indexes: List[int] = None,
        get_n_samples: bool = True,
        pad: bool = True,
        use_batch_seqlen_balance: bool = False,
        topic: str = DEFAULT_TOPIC,
        allow_partial_ready_data: bool = False,
        dp_size: int = 1,
        require_dp_padding: bool = False,
    ) -> Tuple[Dict[str, Union[Tensor, List[Tensor]]], List[int]]:
        """
        Retrieve experience data from the distributed Transfer Dock.

        Steps:
        1. Disallow explicit indexes (must be None for sampling).
        2. Ask the manager to allocate shard(s) and their indexes.
        3. For each shard endpoint, send a GET request over ZMQ with timeout.
        4. Collect raw lists of 1D Tensors from all shards.
        5. Optionally pad and return with global indexes.

        Returns:
            - data_batch: dict mapping column names to either
                * a padded 2D Tensor (if pad=True), or
                * a list of 1D Tensors (if pad=False)
            - returned_indexes: list of all global indexes fetched
        """
        start_time = time.perf_counter()
        if topic is None:
            topic = DEFAULT_TOPIC

        if not experience_columns:
            experience_columns = ray.get(self.manager.get_columns.remote(topic, consumer))
            if not experience_columns:
                raise ValueError(f"No experience_columns provided, and no experience columns registered for consumer '{consumer}' in topic '{topic}'.")
            
        if experience_count is None and indexes is None:
            raise ValueError("Either experience_count or indexes must be provided for get_experience")

        # 2. Allocate shards and indexes
        shard_map: Dict[str, List[int]] = {}
        if indexes is not None:
            shard_map = ray.get(
                self.manager.allocate_shard_for_indexes.remote(
                    topic,
                    consumer,
                    allow_partial_ready_data,
                    experience_columns,
                    indexes,
                )
            )
        else:
            shard_map = ray.get(
                self.manager.allocate_shard_and_indexes.remote(
                    topic,
                    consumer,
                    allow_partial_ready_data,
                    experience_columns,
                    experience_count,
                    get_n_samples,
                    use_batch_seqlen_balance,
                )
            )
        if not shard_map:
            return None, None

        # 3. Send GET to each shard and collect results with timeout
        partial_batches: Dict[str, List[Tensor]] = {col: [] for col in experience_columns}
        all_indexes: List[int] = []

        for endpoint, idxs in shard_map.items():
            sock = self._get_socket(endpoint)
            payload = {
                "topic": topic,
                "experience_columns": experience_columns,
                "indexes": idxs
            }
            sock.send_multipart([b"GET", pickle.dumps(payload)])
            reply = sock.recv_multipart()
            if not (reply and reply[0]):
                raise RuntimeError(f"No response received for GET from {endpoint}")
            if reply[0].startswith(b"ERROR:"):
                err = reply[0].decode() if reply else "No reply"
                raise RuntimeError(f"get_experience: TD_DATA shard error from {endpoint}: {err}")

            response = pickle.loads(reply[0])
            shard_experience: List[List[Tensor]] = deserialize_tensor_lists(response["experience_bytes"])
            returned = response["indexes"]

            # 4. Accumulate per-column lists and global indexes
            for col, lst in zip(experience_columns, shard_experience):
                partial_batches[col].extend(lst)
            all_indexes.extend(returned)

        data_batch = partial_batches
        # Perform DP padding on data batch and indexes to fit dp_size if required
        if require_dp_padding:
            data_batch, all_indexes = padding_experience_for_dp(data_batch, all_indexes, experience_columns, experience_count, dp_size)
        if(pad):
            data_batch = padding_dict_to_tensor_dict(data_batch)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        ray.get(self.manager.accumulate_timing.remote("get", float(elapsed)))
        return data_batch, all_indexes

    def all_consumed(self, consumer: str, topic: str = DEFAULT_TOPIC, get_n_samples: bool = True) -> bool:
        """
        Check if the given consumer has consumed all data in the Transfer Dock.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.all_consumed.remote(topic, consumer, get_n_samples))

    def all_updated(self, column: str, topic: str = DEFAULT_TOPIC) -> bool:
        """
        Check if all data in the specified column has been updated (filled) in the Transfer Dock.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.all_updated.remote(topic, column))

    def increment_ages(self, topic: str = DEFAULT_TOPIC):
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.increment_ages.remote(topic))

    def reset_consumer_status(self, consumer: str, topic: str = DEFAULT_TOPIC, indexes: List[int] = None):
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.reset_consumer_status.remote(consumer, topic, indexes))

    def reset_all(self):
        """Fully reset TD back to post-__init__ state: drop all topics/tables and reset manager state."""
        # NOTE: this removes schemas entirely; add_topic must be called again afterwards.
        ray.get(self.manager.reset_all.remote())
        self.logger.info("TD_Client: Fully reset TensorDock to post-__init__ state (ALL topics dropped).")

    def get_columns(self, consumer, topic: str = DEFAULT_TOPIC) -> List[str]:
        return ray.get(self.manager.get_columns.remote(topic=topic, consumer=consumer))

    def get_metrics(self, topic: str = DEFAULT_TOPIC):
        """Fetch metrics object for a topic."""
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_metrics.remote(topic))

    def get_incomplete_response_num(self, topic: str = DEFAULT_TOPIC):
        return ray.get(self.manager.get_incomplete_response_num(topic))

    def prefetch_request_index(self, experience_num, topic=DEFAULT_TOPIC):
        return ray.get(self.manager.prefetch_request_index.remote(experience_num, topic))

    def get_cur_index(self, topic: str = DEFAULT_TOPIC):
        return ray.get(self.manager.get_cur_index.remote(topic))

    def update_metrics(self, key: str = "", value=None, cumulate: bool = False, topic: str = DEFAULT_TOPIC):
        """Update metrics for a topic."""
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.update_metrics.remote(
            topic, key, value, cumulate=cumulate
        ))

    def create_timing_item(self, name: str) -> None:
        """Create (ensure) a timing item on the manager."""
        ray.get(self.manager.create_timing_item.remote(name))

    def accumulate_timing(self, name: str, seconds: float) -> None:
        """Accumulate elapsed seconds into a timing item on the manager."""
        ray.get(self.manager.accumulate_timing.remote(name, float(seconds)))
    
    def get_timing(self, name: str) -> float:
        """Return a single timing item (seconds)."""
        return ray.get(self.manager.get_timing.remote(name))


    def get_timings(self) -> Dict[str, float]:
        """Return all timing items (a dict of name -> seconds)."""
        return ray.get(self.manager.get_timings.remote())
    
    def reset_timings(self) -> None:
        """Reset all timing items to zero."""
        ray.get(self.manager.reset_timings.remote())

    def get_max_len(self, topic: str = DEFAULT_TOPIC) -> int:
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_max_len.remote(topic))

    def get_partial_rollout_stop_signal(
        self,
        require_max_age_all_finished: bool = True,
        topic: str = DEFAULT_TOPIC
    ) -> bool:
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_partial_rollout_stop_signal.remote(require_max_age_all_finished, topic))

    def get_incomplete_response_num(self, topic: str = DEFAULT_TOPIC) -> int:
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_incomplete_response_num.remote(topic))


def get_tensordock_client(name: str = "TensorDockManager") -> TensorDockClient:
    """
    Get a new TD_Client instance connected to the named TensorDockManager actor.
    This uses Ray's global name registry to locate the manager.
    """
    if name is None:
        name = "TensorDockManager"
    mgr = ray.get_actor(name)
    return TensorDockClient(mgr)