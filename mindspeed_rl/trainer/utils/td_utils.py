import copy
import struct
import heapq
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from mindspeed_rl.utils.pad_process import padding_dict_to_tensor_dict
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F


def trans_data_dict_to_experience(
        experience_dict: Dict[str, Union[torch.Tensor, List[torch.Tensor]]]
) -> Tuple[List[str], List[List[torch.Tensor]]]:
    """
    Split data dict into columns and data list. int64->int32

    Args:
        experience_dict: Data dict.
            {
                "prompts": tensor(
                    [[1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4]]),
                "attention_mask": [
                    tensor([1]),
                    tensor([2, 2]),
                    tensor([3, 3, 3]),
                    tensor([4, 4, 4, 4])]
            }

    Returns: Columns and data list.
        ['prompts', 'attention_mask']
        [
            [
                tensor([1, 1, 1, 1]),
                tensor([2, 2, 2, 2]),
                tensor([3, 3, 3, 3]),
                tensor([4, 4, 4, 4])
            ],
            [
                tensor([1]),
                tensor([2, 2]),
                tensor([3, 3, 3]),
                tensor([4, 4, 4, 4])
            ]
        ]

    """
    # TODO check原TD的这个函数为什么强行int64转32？
    experience_columns = []
    experience_list = []
    for key, value in experience_dict.items():
        if value is not None:
            experience_columns.append(key)
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.int64:
                    value = value.to(torch.int32)
                value = list(torch.unbind(value, dim=0))
            elif isinstance(value, List):
                value = [val.to(torch.int32) if val.dtype == torch.int64 else val for val in value]
            else:
                raise ValueError(f"value type {type(value)} not supported")
            experience_list.append(value)

    return experience_columns, experience_list


# A mapping from torch.dtype to a unique integer ID
DTYPE_TO_ID: Dict[str, int] = {
    'torch.float32': 0, 'torch.float64': 1, 'torch.int32': 2,
    'torch.int64': 3, 'torch.uint8': 4, 'torch.int8': 5,
    'torch.int16': 6, 'torch.bool': 10, 'torch.float16': 11,
}
# A reverse mapping from the integer ID back to the torch.dtype object
ID_TO_DTYPE: Dict[int, torch.dtype] = {
    0: torch.float32, 1: torch.float64, 2: torch.int32,
    3: torch.int64, 4: torch.uint8, 5: torch.int8,
    6: torch.int16, 10: torch.bool, 11: torch.float16,
}


def serialize_tensor_lists(data: List[List[torch.Tensor]]) -> bytes:
    """
    Serializes a List[List[torch.Tensor]] into bytes.

    Assumptions:
    - Tensors within a sub-list must have the same dtype.
    - Tensors are 1D-tensor

    Format: [Header Length (8B)] [Binary Metadata] [Raw Data Payload]
    注: 相比纯C的单拷贝实现会多一次拷贝, 两次拷贝分别发生在.tobyte()和b''.join(). 出于第一性原则, 在此处成为性能瓶颈后再考虑换为纯C实现。
    """
    # _t_start = time.time()
    header_chunks = []
    data_chunks = []  # Temporarily stores the bytes of each tensor

    # 1. Prepare metadata and data chunks
    header_chunks.append(struct.pack('>I', len(data)))
    for sub_list in data:
        if not sub_list:
            # Handle empty sub-lists
            header_chunks.append(struct.pack('>BI', DTYPE_TO_ID['torch.float32'], 0))
            continue

        first_tensor = sub_list[0]
        dtype_str = str(first_tensor.dtype)

        # Ensure the dtype is in our mapping table
        if dtype_str not in DTYPE_TO_ID:
            raise TypeError(f"Unsupported dtype: {dtype_str}. Please add it to the DTYPE_TO_ID map.")

        dtype_id = DTYPE_TO_ID[dtype_str]
        num_tensors = len(sub_list)

        header_chunks.append(struct.pack('>BI', dtype_id, num_tensors))

        lengths = []
        for tensor in sub_list:
            # First copy: from Tensor memory to an independent bytes object
            data_chunks.append(tensor.cpu().numpy().tobytes())
            lengths.append(len(tensor))

        header_chunks.append(struct.pack(f'>{num_tensors}I', *lengths))

    # 2. Aggregate metadata and data
    header_bytes = b''.join(header_chunks)

    # Second copy: merge all independent data chunks into one large payload.
    # This step is handled by the highly optimized C implementation of b''.join() and is very fast.
    payload_bytes = b''.join(data_chunks)

    # 3. Assemble the final message
    header_len_bytes = struct.pack('>Q', len(header_bytes))

    _result = header_len_bytes + header_bytes + payload_bytes
    # print(f"[serialize_tensor_lists] Elapsed: {time.time() - _t_start:.6f} s")
    return _result


def deserialize_tensor_lists(serialized_data: bytes) -> List[List[torch.Tensor]]:
    """
    The corresponding pure Python deserialization function.
    """
    # _t_start = time.time()
    # 1. Unpack the metadata header
    header_len = struct.unpack('>Q', serialized_data[:8])[0]
    header_end = 8 + header_len
    header_bytes = serialized_data[8:header_end]
    payload_bytes = serialized_data[header_end:]

    header_offset = 0
    payload_offset = 0
    result_list = []

    num_sub_lists = struct.unpack('>I', header_bytes[header_offset: header_offset + 4])[0]
    header_offset += 4

    # 2. Reconstruct Tensors from the payload according to the metadata
    for _ in range(num_sub_lists):
        dtype_id, num_tensors = struct.unpack('>BI', header_bytes[header_offset: header_offset + 5])
        header_offset += 5

        new_sub_list = []
        if num_tensors > 0:
            torch_dtype = ID_TO_DTYPE[dtype_id]
            numpy_dtype = np.dtype(str(torch_dtype).replace('torch.', ''))
            item_size = numpy_dtype.itemsize

            lengths_unpack_size = num_tensors * 4
            lengths = struct.unpack(f'>{num_tensors}I',
                                    header_bytes[header_offset: header_offset + lengths_unpack_size])
            header_offset += lengths_unpack_size

            for length in lengths:
                num_bytes = length * item_size
                tensor_bytes = payload_bytes[payload_offset: payload_offset + num_bytes]

                tensor = torch.tensor(np.frombuffer(tensor_bytes, dtype=numpy_dtype))
                new_sub_list.append(tensor)
                payload_offset += num_bytes

        result_list.append(new_sub_list)

    # print(f"[deserialize_tensor_lists] Elapsed: {time.time() - _t_start:.6f} s")
    return result_list


def print_data_dict_full(data_dict):
    """Print every tensor/list-of-tensors in a dict without truncation."""
    torch.set_printoptions(threshold=10_000_000, edgeitems=256, linewidth=500)
    for k, v in data_dict.items():
        if(k == "prompts"):
            print(f"\n== {k} ==")
            if isinstance(v, torch.Tensor):
                print(v)
            elif isinstance(v, list):
                for i, t in enumerate(v):
                    print(f"[{i}]")
                    print(t if isinstance(t, torch.Tensor) else t)
            else:
                print(v)
    torch.set_printoptions(profile="default")


def get_seqlen_balanced_partitions(seqlen_list: List[int], k_partitions: int, equal_size: bool):
    """get order of seq lengths to make partitions balanced, this is
        used in balancing sum of seq length across dp ranks and micro batches
    Parameters:
        seqlen_list (List[int]):
            seq lengths of each items
        k_partitions (int):
            resulting number of partitions
        equal_size (bool):
            if True, number of items in each partitions must be equal.
            if False, only consider balancing the sum, each partition can have
            variable number of items
    Returns:
        partitions (List[List[int]]):
            return k_partitions list containing the index of items.
    """
    if k_partitions > len(seqlen_list):
        raise ValueError(f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]")

    def _check_and_sort_partitions(partitions):
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        return sorted_partitions

    partitions = heapq_partition(seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
    return _check_and_sort_partitions(partitions)

def heapq_partition(seqlen_list: List[int], k_partitions: int, equal_size: bool):
    equal_part_num = len(seqlen_list) // k_partitions

    sorted_seqlen = sorted([(seqlen, i) for i, seqlen in enumerate(seqlen_list)], reverse=True)

    # Initialize the heap: each group maintains [current sum, number of elements, group index, elements in the group]
    groups = [[0, 0, i, []] for i in range(k_partitions)]
    heapq.heapify(groups)

    partitions = []
    for seqlen, i in sorted_seqlen:
        current_group = heapq.heappop(groups)
        current_group[3].append(i)
        current_group[0] += seqlen
        current_group[1] += 1
        if equal_size:
            if current_group[1] < equal_part_num:
                heapq.heappush(groups, current_group)
            else:
                partitions.append(current_group[3])
        else:
            heapq.heappush(groups, current_group)

    partitions.extend([group[3] for group in groups])

    if equal_size:
        for i, partition in enumerate(partitions):
            if len(partition) * k_partitions != len(seqlen_list):
                raise ValueError(f"Partition {i} has {len(partition)} items, expected {len(seqlen_list) // k_partitions}")
    return partitions

def prepare_prompts_experience(
        batch: Dict[str, torch.Tensor], n_samples_per_prompt, dataset_additional_keys: List[str] = None, indexes=None, add_another_batch=False,
):
    """Prepare prompts experiences to put into TD.

    Args:
        batch: Batch datas from original dataloader.
        n_samples_per_prompt: n_samples_per_prompt
        dataset_additional_keys: The additional experience types from the dataset.
        indexes: Batch datas indexes.
    Returns: TensorDict

    """

    prompts = batch["prompts"]
    prompt_length = []
    for prompt in prompts:
        for _ in range(n_samples_per_prompt):
            prompt_length.append(torch.tensor([len(prompt)]))

    prompts_data = prompts
    prompts = []
    for prompt in prompts_data:
        for _ in range(n_samples_per_prompt):
            prompts.append(copy.deepcopy(prompt))

    add_vals = {}
    for add_keys in dataset_additional_keys:
        if add_keys in batch.keys():
            values = []
            for value in batch[add_keys]:
                for _ in range(n_samples_per_prompt):
                    values.append(value)
            add_vals[add_keys] = values
    prompt_nums = len(prompt_length)
    if add_another_batch:
        indexes = [prompt_nums + i for i in range(prompt_nums)]
    elif indexes is None:
        indexes = [i for i in range(len(prompt_length))]

    data_dict = dict(
        {"prompt_length": prompt_length, "prompts": prompts}, **add_vals
    )
    return padding_dict_to_tensor_dict(data_dict), indexes

def prepare_dummy_response(indexes: List[int] = None):
    if not indexes:
        raise ValueError("No indexes provided for put_dummy_response.")

    dummy_responses = [torch.tensor([-1], dtype=torch.int32) for _ in range(len(indexes))]
    dummy_response_length = [torch.tensor([0], dtype=torch.int32) for _ in range(len(indexes))]
    dummy_dict = dict(
        {"responses": dummy_responses, "response_length": dummy_response_length}
    )

    return padding_dict_to_tensor_dict(dummy_dict)

def padding_experience_for_dp(experience_batch, indexes, experience_columns, experience_count, dp_size):
    sample_num = len(indexes)
    if sample_num < experience_count and sample_num > 0:
        min_dp_size_multiple = ((sample_num + dp_size - 1) // dp_size) * dp_size
        indexes_extend = indexes + [-2] * (min_dp_size_multiple - sample_num)
        for col in experience_columns:
            for _, _ in enumerate(indexes_extend[sample_num:]):
                experience_batch[col].append(experience_batch[col][sample_num - 1])
        indexes = indexes_extend

    return experience_batch, indexes
