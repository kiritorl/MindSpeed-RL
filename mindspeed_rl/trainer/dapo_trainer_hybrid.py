# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.

from typing import List, Union
import time
import ray

from mindspeed_rl.trainer.utils.td_client import get_tensordock_client
from mindspeed_rl.trainer.utils.td_mgr import TensorDockManager
from mindspeed_rl.trainer.utils.td_utils import prepare_prompts_experience, prepare_dummy_response
from mindspeed_rl.utils.tokenizer import BaseTokenizer
from mindspeed_rl.workers.dynamic_sampling import DynamicSampling
from mindspeed_rl.workers.rule_reward import RuleReward
from mindspeed_rl.trainer.base import RayBaseTrainer
from mindspeed_rl.trainer.utils.compute_utils import compute_advantage, compute_dapo_data_metrics
from mindspeed_rl.workers.scheduler.launcher import RayActorGroup
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.metrics import Metric
from mindspeed_rl.utils.utils import metrics_post_processing, compute_tps, metrics_sort, is_multimodal


class RayDAPOTrainer(RayBaseTrainer):
    """
    RayDAPOTrainer class. This trainer runs on the driver process on a single CPU/GPU node.

    Args:
        actor_worker: RayActorGroup The actor worker group.
        reward_list: List[Union[RayActorGroup, RuleReward]] List of reward workers or rule-based rewards.
        train_iters: int = 1 The number of training iterations.
        save_interval: int = 1 The interval (in iterations) for saving checkpoints.
        kl_ctrl_type: str = 'fixed' The type of KL divergence control (e.g., 'fixed', 'adaptive').
        adv_estimator: str = "group_norm" The method for estimating advantages (e.g., 'group_norm', 'mean').
        kl_horizon: int = 1000 The time horizon for KL divergence control (used in adaptive methods).
        kl_target: float = 100.0 The target value for KL divergence (used in adaptive methods).
        init_kl_coef: float = 0.01 The initial coefficient for KL divergence penalty.
        global_batch_size: int = 1 The global batch size for training (number of prompts per iteration).
        n_samples_per_prompt: int = 1 The number of samples generated per prompt.
        tokenizer: BaseTokenizer = None tokenizer to use.
        dataset_additional_keys: List[str] = None Additional keys to include in the dataset.
        blocking: bool = False  Whether to enable blocking mode.
        num_cpus_for_local_task: int = 1 Number of CPUs for local ray task.
        **kwargs: Additional parameters for base class argument passing.
    """

    def __init__(
            self,
            actor_worker: RayActorGroup,
            reward_list: List[Union[RayActorGroup, RuleReward]],
            dynamic_sampling_list: List[DynamicSampling],
            train_iters: int = 1,
            save_interval: int = 1,
            kl_ctrl_type: str = 'fixed',
            adv_estimator: str = "group_norm",
            kl_horizon: int = 1000,
            kl_target: float = 100.0,
            init_kl_coef: float = 0.01,
            global_batch_size: int = 1,
            micro_batch_size: int = 1,
            n_samples_per_prompt: int = 1,
            tokenizer: BaseTokenizer = None,
            dataset_additional_keys: List[str] = None,
            blocking: bool = False,
            guarantee_order: bool = False,
            num_cpus_for_local_task: int = 1,
            partial_rollout_max_split: int = 1,
            **kwargs
    ):
        super().__init__(
            actor_worker,
            None,
            reward_list,
            train_iters=train_iters,
            save_interval=save_interval,
            kl_ctrl_type=kl_ctrl_type,
            kl_horizon=kl_horizon,
            kl_target=kl_target,
            adv_estimator=adv_estimator,
            init_kl_coef=init_kl_coef,
            global_batch_size=global_batch_size,
            micro_batch_size=micro_batch_size,
            n_samples_per_prompt=n_samples_per_prompt,
            tokenizer=tokenizer,
            dataset_additional_keys=dataset_additional_keys,
            blocking=blocking,
            guarantee_order=guarantee_order,
            num_cpus_for_local_task=num_cpus_for_local_task,
            partial_rollout_max_split=partial_rollout_max_split,
            **kwargs
        )

        self.td_mgr = None
        self.td = None
        self.metrics = Metric()
        self.kwargs = kwargs
        self.should_filter = self.kwargs['filter_groups_enable']
        self.max_num_prompt_in_batch = self.kwargs['filter_groups_train_batch_size']
        self.max_num_gen_batches = self.kwargs['filter_groups_max_batches']
        self.num_prompt_in_batch = 0
        self.num_gen_batches = 0
        self.reuse_image_embeds = self.actor_worker.rl_config.reuse_image_embeds
        self.dynamic_sampling_list = dynamic_sampling_list
        self.addition_columns = ['metric_for_dapo']
        self.addition_consumers = ["dynamic_sampling", "dapo_metrics"]
        if self.dataset_additional_keys:
            self.addition_columns.extend(self.dataset_additional_keys)
        self.enable_partial_rollout = self.partial_rollout_max_split > 1
        if self.enable_partial_rollout:
            self.td_max_len = self.global_batch_size * 2
        else:
            self.td_max_len = self.global_batch_size
        self.transfer_dock_init()
        self.set_actor_log_prob_skip_flag()

    def transfer_dock_init(self):
        
        #TODO get *nums_td_data* and *base_port* from the config file
        nums_td_data = 1
        base_port = None

        self.td_mgr = TensorDockManager.remote(nums_td_data, base_port)
        ray.get(self.td_mgr.init_ready.remote())
        self.td = get_tensordock_client()

        experience_columns = ["prompts", "prompt_length", "responses", "response_length", "attention_mask", "labels",
            "input_ids", "input_ids_length", "actor_rollout", "rm_scores", "token_level_rewards", "old_log_prob",
            "ref_log_prob", "advantages", "returns"]
        experience_consumers = ["trainer", "actor_rollout", "actor_image_embeds", "actor_log_prob", "ref_log_prob",
            "actor_train", "compute_advantage", "rule_reward", "reward_scores"]

        if self.addition_columns :
            for column in self.addition_columns :
                if column not in experience_columns :
                    experience_columns.append(column)

        if self.addition_consumers :
            for consumer in self.addition_consumers :
                if consumer not in experience_consumers :
                    experience_consumers.append(consumer)

        consumer_columns = {
            "actor_rollout" : ['prompts', 'prompt_length'],
            "actor_image_embeds" : ["input_ids"],
            "actor_log_prob" : ["input_ids", "responses", "response_length", "prompt_length"],
            "ref_log_prob" : ["input_ids", "responses", "response_length", "prompt_length"],
            "actor_train" : ["responses", "advantages", "old_log_prob", "ref_log_prob", "input_ids", "response_length", "prompt_length"],
            "rule_reward" : ["prompts", "responses", "response_length", *self.actor_worker.megatron_config.dataset_additional_keys],  # additional_key
            "reward_scores" : ["input_ids", "prompt_length", "responses", "response_length", *self.actor_worker.megatron_config.dataset_additional_keys],  # additional_key
            "dapo_metrics" : ["rm_scores", "responses", "advantages", "returns", "prompt_length", "response_length"],
        }

        if self.enable_partial_rollout :
            consumer_columns["actor_rollout"].extend(["responses", "response_length", "age"])

        mm_experience_consumers = []
        if is_multimodal(): 
                consumer_columns["actor_log_prob"].extend(["attention_mask", "position_ids", "input_ids_length"])
                consumer_columns["ref_log_prob"].extend(["attention_mask", "position_ids", "input_ids_length"])
                consumer_columns["actor_train"].extend(["attention_mask", "position_ids"])
                mm_experience_columns = ['image', 'pixel_values',  # 'pixel_values_videos'
                    'image_grid_thw',  # 'video_grid_thw
                    'image_shape', 'labels', 'vit_embeds', 'position_ids', 'image_num', 'video', 'video_shape', 'video_fps',
                    'video_num']
                mm_experience_consumers = experience_consumers

                mm_consumer_columns = {
                    "actor_rollout" : ["image", "image_shape", "image_num", "video", "video_shape", "video_fps",
                        "video_num"],
                    "actor_log_prob" : ["pixel_values", "image_grid_thw", "image_num", "video_num"],
                    "ref_log_prob" : ["pixel_values", "image_grid_thw", "image_num", "video_num"],
                    "actor_train" : ["pixel_values", "image_grid_thw", "image_num", "video_num"],
                    "rule_reward" : ["labels"],
                }

                if self.reuse_image_embeds :
                    mm_consumer_columns["actor_image_embeds"] = ["pixel_values", "image_grid_thw", "image_num", "video_num"]
                    mm_consumer_columns["actor_rollout"] = ["vit_embeds", "image_grid_thw", "image_num", "video_num"]
                    mm_consumer_columns["actor_log_prob"] = ["vit_embeds", "image_grid_thw", "image_num", "video_num"]
                    mm_consumer_columns["ref_log_prob"] = ["vit_embeds", "image_grid_thw", "image_num", "video_num"]
                    mm_consumer_columns["actor_train"] = ["vit_embeds", "image_grid_thw", "image_num", "video_num"]

        if self.should_filter:
            # TODO: max_age, GBS_train
            self.td.add_topic(self.max_num_prompt_in_batch, self.n_samples_per_prompt, metrics=self.metrics, experience_columns=experience_columns,timeout=300.0, experience_consumers=experience_consumers)
            # TODO: max_age, GBS_train
            self.td.add_topic(self.td_max_len, self.n_samples_per_prompt, metrics=self.metrics, experience_columns=experience_columns,timeout=300.0, experience_consumers=experience_consumers, topic="sampling")

            if is_multimodal():
                self.td.add_topic(
                        prompts_num=self.td_max_len, n_samples_per_prompt=self.n_samples_per_prompt, experience_columns=mm_experience_columns,timeout=300.0, experience_consumers=mm_experience_consumers, metrics=self.metrics, topic="multimodal")
                self.td.add_topic(
                        prompts_num=self.global_batch_size, n_samples_per_prompt=self.n_samples_per_prompt, experience_columns=mm_experience_columns,timeout=300.0, experience_consumers=mm_experience_consumers, metrics=self.metrics, topic="multimodal_sampling")

            for sampling in self.dynamic_sampling_list:
                sampling.init_transfer_dock.remote()
        else:
            self.td.add_topic(self.max_num_prompt_in_batch, self.n_samples_per_prompt, metrics=self.metrics, experience_columns=experience_columns,timeout=300.0, experience_consumers=experience_consumers)
            if is_multimodal():
                self.td.add_topic(
                        prompts_num=self.td_max_len, n_samples_per_prompt=self.n_samples_per_prompt, experience_columns=mm_experience_columns,timeout=300.0, experience_consumers=mm_experience_consumers, metrics=self.metrics, topic="multimodal") 

        self.td.register_consumer_columns_mapping(consumer_columns)
        if is_multimodal():
                self.td.register_consumer_columns_mapping(mm_consumer_columns, "multimodal")
        self.actor_worker.sync_init_transfer_dock()
        if self.ref_worker:
            self.ref_worker.sync_init_transfer_dock()
        for reward in self.reward_list:
            if hasattr(reward, 'sync_init_transfer_dock'):
                reward.sync_init_transfer_dock()
            else:
                reward.init_transfer_dock.remote()

    def set_actor_log_prob_skip_flag(self):
        if self.should_filter:
            global_batch_size = self.max_num_prompt_in_batch
        else:
            global_batch_size = self.global_batch_size
        mini_batch_size = self.actor_worker.rl_config.mini_batch_size
        epochs = self.actor_worker.rl_config.epochs
        self.skip_actor_log_prob = (global_batch_size * self.n_samples_per_prompt == mini_batch_size and epochs == 1)
        self.actor_worker.skip_actor_log_prob = self.skip_actor_log_prob

    def put_experience_data(self, batch, data_num, add_another_batch):
        if self.should_filter:
            self.td.clear_topic(topic="sampling")
            index_list = self.td.prefetch_request_index(data_num, topic="sampling")
            if index_list:
                if is_multimodal():
                    self.td.clear_topic(topic="multimodal_sampling")
                    self.td.put_experience(data_dict=batch, indexes=[i for i in range(len(batch['prompts']) * self.n_samples_per_prompt)], topic="multimodal_sampling")
                batch, indexes = prepare_prompts_experience(batch, self.n_samples_per_prompt, self.dataset_additional_keys,
                                                        indexes=index_list, add_another_batch=add_another_batch)
                self.td.put_experience(data_dict=batch, indexes=indexes, topic="sampling")
                if self.enable_partial_rollout:
                    dummy_response = prepare_dummy_response(indexes=indexes)
                    self.td.put_experience(data_dict=dummy_response, indexes=indexes, topic="sampling", data_status="partial_ready") 
        else:
            if is_multimodal():
                self.td.clear_topic(topic="multimodal")
                self.td.put_experience(data_dict=batch, indexes=[i for i in range(len(batch['prompts']) * self.n_samples_per_prompt)], topic="multimodal")
            batch, indexes = prepare_prompts_experience(batch, self.n_samples_per_prompt, self.dataset_additional_keys,
                                                    add_another_batch=add_another_batch)
            self.td.put_experience(data_dict=batch, indexes=indexes)
            if self.enable_partial_rollout:
                dummy_response = prepare_dummy_response(indexes=indexes)
                self.td.put_experience(data_dict=dummy_response, indexes=indexes, data_status="partial_ready") 

    def fit(self, data_loader):
        """
        The utils loop of DAPO
        """
        logger = Loggers('dapo_trainer_hybrid')
        metrics = Metric()

        data_iters = iter(data_loader)
        data_iters_max_num = len(data_loader)
        data_iters_cur_num = 0
        iteration = self.actor_worker.get_iteration()

        if self.blocking:
            logger.info('sync start dapo training at iteration: {}/{} ...'.format(iteration, self.train_iters))
        else:
            logger.info('async start dapo training at iteration: {}/{} ...'.format(iteration, self.train_iters))

        data_num = self.global_batch_size * self.n_samples_per_prompt
        if self.enable_partial_rollout:
            first_batch = next(data_iters)
            data_iters_cur_num += 1
            self.put_experience_data(first_batch, data_num, add_another_batch=False)

        all_time = 0
        while iteration < self.train_iters:
            start_time = time.time()
            if data_iters_cur_num == data_iters_max_num:
                logger.info(f"dapo fit refresh data_iters")
                data_iters = iter(data_loader)
                data_iters_cur_num = 0

            batch = next(data_iters)
            data_iters_cur_num += 1

            last_iter = iteration == self.train_iters - 1
            data_num = self.global_batch_size * self.n_samples_per_prompt
            if self.enable_partial_rollout:
                if not last_iter:
                    self.put_experience_data(batch, data_num, add_another_batch=True)
            else:
                self.put_experience_data(batch, data_num, add_another_batch=False)
            
            # generate sequences
            logger.info(f"dapo fit generate_sequences")
            if self.should_filter:
                self.actor_worker.enter_infer_mode(blocking=self.blocking)

            if self.enable_partial_rollout and not self.skip_actor_log_prob:
                self.actor_worker.generate_sequences(blocking=True)
            else:
                self.actor_worker.generate_sequences(blocking=self.blocking)

            # compute rm scores.
            logger.info(f"dapo fit compute_rm_score")
            rule_reward = []
            for reward_worker in self.reward_list:
                if isinstance(reward_worker, RayActorGroup):
                    reward_worker.compute_rm_score(blocking=self.blocking)
                else:
                    rule_reward.append(reward_worker.compute_rm_score.remote())

            if self.should_filter:
                # dynamic sampling
                logger.info(f"dapo fit dynamic_sampling")
                should_continue = self.dynamic_sampling()
                if should_continue:
                    end_time = time.time()
                    all_time += end_time - start_time
                    continue

                self.actor_worker.exit_infer_mode(blocking=self.blocking)
                data_num = self.max_num_prompt_in_batch * self.n_samples_per_prompt

            logger.info(f"dapo fit compute_advantage")
            # compute advantages, executed on the driver process
            self.compute_advantage(data_num, blocking=False, guarantee_order=self.guarantee_order)

            logger.info(f"dapo fit compute_log_prob {self.skip_actor_log_prob}")
            # compute old log_prob
            if not self.skip_actor_log_prob:
                self.actor_worker.compute_log_prob(blocking=self.blocking)

            self.actor_worker.wait_all_ref_objs_run_over()

            for reward in self.reward_list:
                if hasattr(reward, 'wait_all_ref_objs_run_over'):
                    reward.wait_all_ref_objs_run_over()

            logger.info(f"dapo fit update")
            # update actor
            self.actor_worker.update(self.kl_ctrl, self.skip_actor_log_prob)

            logger.info(f"dapo fit compute_dapo_data_metrics")
            # collect metrics
            dapo_data_metrics = compute_dapo_data_metrics(self.td,
                                                          data_num,
                                                          self.tokenizer,
                                                          data_num,
                                                          self.guarantee_order)
            metrics_result = self.td.get_metrics()
            end_time = time.time()
            all_time += end_time - start_time

            metrics = self.process_metric(all_time, metrics_result, dapo_data_metrics, metrics)
            iteration += 1
            all_time = 0
            logger.info(metrics.metric, iteration, self.train_iters)
            if self.tensorboard is not None:
                for k, v in metrics.metric.items():
                    self.tensorboard.add_scalar(f"train/{k}", v, iteration)
            if self.wandb is not None:
                self.wandb.log_metrics(metrics.metric, iteration)
            if iteration % self.save_interval == 0 or iteration == self.train_iters:
                self.save_checkpoint(iteration)

            if self.enable_partial_rollout:
                self.td.refine_topic_for_partial_rollout(topic="sampling") if self.should_filter else self.td.refine_topic_for_partial_rollout()
            else:
                self.td.clear_topic(topic="sampling") if self.should_filter else self.td.clear_topic()
            if self.enable_partial_rollout:
                self.td.increment_ages(topic="sampling") if self.should_filter else self.td.increment_ages()
            if self.should_filter:
                logger.info(f"dapo fit clear")
                # 刷新current train prompt num, 和filter_groups_train_batch_size比较
                self.num_prompt_in_batch = 0
                # 刷新current gen batch num, 和filter_groups_max_batches比较
                self.num_gen_batches = 0

        logger.info('after dapo training is done')
        ray.shutdown()

    def dynamic_sampling(self):
        logger = Loggers("dynamic_sampling")
        self.num_gen_batches += 1

        sampling_list = []
        for sampling in self.dynamic_sampling_list:
            sampling_list.append(sampling.dynamic_sampling.remote())
        ray.get(sampling_list)
        experience_data_num = self.td.get_cur_index()
        self.num_prompt_in_batch = experience_data_num // self.n_samples_per_prompt
        logger.info(f"dynamic_sampling: num_prompt_in_batch {self.num_prompt_in_batch}")

        if self.num_prompt_in_batch < self.max_num_prompt_in_batch:
            if self.max_num_gen_batches <= 0 or self.num_gen_batches < self.max_num_gen_batches:
                return True
            else:
                raise ValueError('Generated too many. Please check your data.')

        return False

    def compute_advantage(self, data_num, blocking=False, guarantee_order=False):
        experience_count = self.micro_batch_size

        start_adv_time = time.time()
        compute_advantage_ref = compute_advantage.options(num_cpus=self.num_cpus_for_local_task).remote(
            self.gamma,
            self.lam,
            adv_estimator=self.adv_estimator,
            experience_count=experience_count,
            tokenizer=self.tokenizer,
            global_batch_size=data_num,
            guarantee_order=guarantee_order,
            n_sample_per_prompt=self.n_samples_per_prompt
        )
        if blocking:
            ray.get(compute_advantage_ref)
        end_adv_time = time.time()
        self.td.update_metrics(
            "timing/adv",
            value=[round(end_adv_time, 4), round(start_adv_time, 4)],
            cumulate=True
        )
        self.td.update_metrics(
            "end_time/end_adv_time",
            value=[round(end_adv_time, 4)],
            cumulate=True
        )

    def process_metric(self, all_time, metrics_result, dapo_data_metrics, metrics):
        if self.should_filter:
            enter_infer_time_list = metrics_result.metric.get("timing/resharding_enter_infer", [0])
            exit_infer_time_list = metrics_result.metric.get("timing/resharding_exit_infer", [0])
            resharding_to_infer_time_list = []
            for enter_infer_time, exit_infer_time in zip(enter_infer_time_list, exit_infer_time_list):
                resharding_to_infer_time = enter_infer_time + exit_infer_time
                resharding_to_infer_time_list.append(resharding_to_infer_time)
            metrics_result.update("timing/resharding_to_infer", resharding_to_infer_time_list)
        metrics_result = metrics_post_processing(metrics_result)
        metrics_result = metrics_sort(metrics_result, all_time)
        metrics.update(value=metrics_result)
        metrics.update(value=dapo_data_metrics)

        if self.should_filter:
            metrics.update("train/num_gen_batches", self.num_gen_batches)
            tps = compute_tps(self.kwargs, dapo_data_metrics, self.global_batch_size * self.num_gen_batches,
                              self.n_samples_per_prompt, all_time)
            update_tps = compute_tps(self.kwargs, dapo_data_metrics, self.max_num_prompt_in_batch,
                                     self.n_samples_per_prompt, metrics_result["timing/update"])
            vllm_tps = compute_tps(self.kwargs, dapo_data_metrics, self.global_batch_size * self.num_gen_batches,
                                   self.n_samples_per_prompt, metrics.metric["timing/rollout"])
        else:
            tps = compute_tps(self.kwargs, dapo_data_metrics, self.global_batch_size,
                              self.n_samples_per_prompt, all_time)
            update_tps = compute_tps(self.kwargs, dapo_data_metrics, self.global_batch_size,
                                     self.n_samples_per_prompt, metrics_result["timing/update"])
            vllm_tps = compute_tps(self.kwargs, dapo_data_metrics, self.global_batch_size,
                                   self.n_samples_per_prompt, metrics_result["timing/rollout"])
        metrics.update("e2e_tps", tps)
        metrics.update("update_tps", update_tps)
        metrics.update("vllm_tps", vllm_tps)

        metrics.remove_key("timing/non_overlap_reference_model")
        metrics.remove_key("timing/non_overlap_rule_reward")
        metrics.remove_key("timing/rule_reward")
        metrics.remove_key("actor/kl_loss")

        return metrics

    def save_checkpoint(self, iteration: int):
        self.actor_worker.save_checkpoint(iteration)