# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for working with Mapping objects in auto_deploy.

This module provides:
1. MappingSerializer - Serialize/deserialize Mapping for @torch.library.custom_op
2. Utility functions - from_config, print_grid, print_rank
"""

import json

from tensorrt_llm.mapping import Mapping

from .logger import ad_logger


class MappingSerializer:
    """Serializer for Mapping objects to/from JSON string for custom ops.

    **Why this class exists:**

    PyTorch's @torch.library.custom_op decorator has strict requirements on parameter
    types and does NOT support composite types like objects or Dict[str, Any]. It only
    supports primitives (int, float, bool, str), Tensors, and simple collections
    (List[Tensor], List[int], Optional[...]).

    The natural approach would be to use Mapping.to_dict() and pass a Dict[str, int],
    but this is not possible. Instead, we serialize the Mapping to a JSON string,
    which IS supported by @torch.library.custom_op.

    **Design:**

    This class uses Mapping.to_dict() and Mapping.from_dict() for serialization,
    with JSON as the wire format. This provides automatic forward compatibility
    when new fields are added to Mapping.

    **Usage:**

        # In graph transformation (sharding.py)
        config = MappingSerializer.serialize(mapping, max_num_tokens=8192)
        # Pass config as str to custom op

        # In custom op implementation (trtllm_moe.py)
        mapping = MappingSerializer.deserialize(config)
        max_num_tokens = MappingSerializer.get_max_num_tokens(config)
        # Now have full Mapping object with all fields

    See Also:
        - PyTorch custom ops docs: https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html
    """

    # Key for max_num_tokens in the JSON (not part of Mapping, but needed for MoE)
    _MAX_NUM_TOKENS_KEY = "_max_num_tokens"

    @classmethod
    def serialize(cls, mapping: Mapping, max_num_tokens: int = 0) -> str:
        """Serialize Mapping to JSON string for custom ops.

        Args:
            mapping: The Mapping object to serialize (contains all distributed config)
            max_num_tokens: Maximum number of tokens for workspace allocation (MoE-specific)

        Returns:
            JSON string encoding all fields from Mapping + max_num_tokens
        """
        data = mapping.to_dict()
        data[cls._MAX_NUM_TOKENS_KEY] = max_num_tokens
        return json.dumps(data)

    @classmethod
    def get_max_num_tokens(cls, config: str) -> int:
        """Extract max_num_tokens from serialized config.

        This is a separate method because max_num_tokens is not part of the
        Mapping object itself - it's an additional parameter for MoE workspace allocation.

        Args:
            config: Serialized mapping configuration from serialize()

        Returns:
            max_num_tokens value
        """
        data = json.loads(config)
        return data.get(cls._MAX_NUM_TOKENS_KEY, 0)

    @classmethod
    def deserialize(cls, config: str) -> Mapping:
        """Reconstruct Mapping from serialized JSON string.

        Args:
            config: Serialized mapping configuration from serialize()

        Returns:
            Mapping object with all fields restored from the serialized config
        """
        data = json.loads(config)
        # Remove our custom field before passing to Mapping.from_dict()
        data.pop(cls._MAX_NUM_TOKENS_KEY, None)
        return Mapping.from_dict(data)

    @classmethod
    def from_config(cls, ad_config, world_size: int, rank: int) -> Mapping:
        """Initialize Mapping from LlmArgs configuration.

        This method extracts the distributed mapping configuration from
        ad_config.transforms['detect_sharding']['dist_mapping'] and creates
        a proper Mapping object.

        When enable_attention_dp=True, enforces 1D MoE parallelism:
        - dp_tp_only=False (default): EP-only (moe_ep_size=world_size, moe_tp_size=1)
        - dp_tp_only=True: TP-only (moe_tp_size=world_size, moe_ep_size=1)

        2D MoE parallelism (EP+TP) is NOT supported with attention-DP.

        Args:
            ad_config: LlmArgs configuration object containing transform configs
            world_size: Total number of processes in the distributed setup
            rank: Current process rank

        Returns:
            Mapping object initialized from config, with fallback to defaults

        Example:
            >>> mapping = MappingSerializer.from_config(ad_config, world_size=8, rank=0)
            >>> print(mapping.moe_ep_size)  # Access MoE expert parallelism size
        """
        # Extract config from transforms
        sharding_config = ad_config.transforms.get("detect_sharding", {})
        dist_mapping_config = sharding_config.get("dist_mapping", {})
        enable_attention_dp = sharding_config.get("enable_attention_dp", False)
        dp_tp_only = sharding_config.get("dp_tp_only", False)

        # Determine MoE parallelism dimensions
        if enable_attention_dp:
            # EP + TP 2D parallelism is currently NOT supported with attention-DP.
            # Enforce 1D parallelism to avoid broken 2D case.
            if dp_tp_only:
                # TP-only: all experts on all GPUs, use allgather + reducescatter
                moe_tp_size = world_size
                moe_ep_size = 1
                ad_logger.info(
                    f"Attention-DP with TP-only MoE: moe_tp_size={moe_tp_size}, moe_ep_size={moe_ep_size}"
                )
            else:
                # EP-only: experts sharded across GPUs, use all-to-all dispatch/combine
                moe_ep_size = world_size
                moe_tp_size = 1
                ad_logger.info(
                    f"Attention-DP with EP-only MoE: moe_ep_size={moe_ep_size}, moe_tp_size={moe_tp_size}"
                )
        else:
            # No attention-DP: use dist_mapping config or defaults
            moe_tp_size = dist_mapping_config.get("moe_tp", 1)
            moe_ep_size = dist_mapping_config.get("moe_ep", world_size)

        # Create Mapping with proper distributed configuration
        try:
            mapping = Mapping(
                world_size=world_size,
                rank=rank,
                tp_size=dist_mapping_config.get("tp", world_size),
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                moe_cluster_size=dist_mapping_config.get("moe_cluster", 1),
                enable_attention_dp=enable_attention_dp,
            )
        except ValueError as e:
            ad_logger.warning(f"Invalid parallel grid config: {e}")
            ad_logger.warning("Defaulting to TP-only sharding (EP only for MoE)")
            mapping = Mapping(
                world_size=world_size,
                rank=rank,
                tp_size=world_size,
                moe_tp_size=1,
                moe_ep_size=world_size,
                moe_cluster_size=1,
            )

        return mapping

    @classmethod
    def print_grid(cls, mapping: Mapping) -> str:
        """Pretty print the grid of the mapping."""
        return (
            "process grid: [TP, MoE_TP, MoE_EP] = "
            + f"[{mapping.tp_size}, {mapping.moe_tp_size}, {mapping.moe_ep_size}]"
        )

    @classmethod
    def print_rank(cls, mapping: Mapping) -> str:
        """Pretty print the rank of the mapping."""
        return f"rank: [{mapping.rank}, {mapping.moe_tp_rank}, {mapping.moe_ep_rank}]"
