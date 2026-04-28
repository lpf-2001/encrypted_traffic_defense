from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import random


@dataclass(frozen=True)
class PacketContext:
    flow_id: bytes
    ordinal: int


@dataclass(frozen=True)
class PerturbationMetadata:
    payload_length: int
    value_changed_bytes: int
    position_changed_bytes: int
    touched_bytes: int

    def to_dict(self) -> dict[str, float | int]:
        length = max(self.payload_length, 1)
        return {
            "payload_length": self.payload_length,
            "value_changed_bytes": self.value_changed_bytes,
            "position_changed_bytes": self.position_changed_bytes,
            "touched_bytes": self.touched_bytes,
            "value_change_ratio": self.value_changed_bytes / length,
            "position_change_ratio": self.position_changed_bytes / length,
            "touched_ratio": self.touched_bytes / length,
        }


def _derive_seed(key: bytes, ctx: PacketContext, purpose: bytes) -> bytes:
    ordinal = ctx.ordinal.to_bytes(8, byteorder="big", signed=False)
    material = ctx.flow_id + ordinal + purpose
    return hmac.new(key, material, hashlib.sha256).digest()


def _keystream(seed: bytes, size: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        output.extend(block)
        counter += 1
    return bytes(output[:size])


def _xor_bytes(left: bytes, right: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(left, right))


def _build_permutation(length: int, seed: bytes) -> list[int]:
    order = list(range(length))
    rng = random.Random(int.from_bytes(seed[:16], byteorder="big", signed=False))
    rng.shuffle(order)
    return order


def _invert_permutation(order: list[int]) -> list[int]:
    inverse = [0] * len(order)
    for source, target in enumerate(order):
        inverse[target] = source
    return inverse


def _permute_blocks(data: bytes, block_size: int, order: list[int]) -> bytes:
    full_block_count = len(order)
    full_size = full_block_count * block_size
    tail = data[full_size:]
    blocks = [
        data[index * block_size : (index + 1) * block_size]
        for index in range(full_block_count)
    ]
    permuted = [blocks[index] for index in order]
    return b"".join(permuted) + tail


def _build_byte_substitution(seed: bytes) -> tuple[list[int], list[int]]:
    forward = list(range(256))
    rng = random.Random(int.from_bytes(seed[16:], byteorder="big", signed=False))
    rng.shuffle(forward)
    inverse = [0] * 256
    for src, dst in enumerate(forward):
        inverse[dst] = src
    return forward, inverse


def _sample_k_indices(count: int, k: int, seed: bytes) -> list[int]:
    if count <= 0 or k <= 0:
        return []
    k = min(k, count)
    indices = list(range(count))
    rng = random.Random(int.from_bytes(seed, byteorder="big", signed=False))
    return sorted(rng.sample(indices, k))


class ReversibleMorpher:
    def __init__(
        self,
        key: str,
        mode: str = "xor-shuffle",
        block_size: int = 16,
        edit_fraction: float = 1.0,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if not (0.0 <= edit_fraction <= 1.0):
            raise ValueError("edit_fraction must be in [0, 1]")
        if mode not in {
            "identity",
            "xor",
            "xor-shuffle",
            "byte-sub",
            "byte-sub-shuffle",
            "sparse-xor-shuffle",
            "prefix-xor-shuffle",
            "prefix-swap-xor",
            "sparse-pad",
        }:
            raise ValueError(f"unsupported mode: {mode}")
        self.key = key.encode("utf-8")
        self.mode = mode
        self.block_size = block_size
        self.edit_fraction = edit_fraction

    def transform(self, payload: bytes, ctx: PacketContext) -> bytes:
        transformed, _ = self.transform_with_metadata(payload, ctx)
        return transformed

    def transform_with_metadata(
        self,
        payload: bytes,
        ctx: PacketContext,
    ) -> tuple[bytes, PerturbationMetadata]:
        if self.mode == "identity":
            metadata = PerturbationMetadata(
                payload_length=len(payload),
                value_changed_bytes=0,
                position_changed_bytes=0,
                touched_bytes=0,
            )
            return payload, metadata

        if self.mode in {"xor", "xor-shuffle"}:
            seed = _derive_seed(self.key, ctx, b"xor")
            transformed = _xor_bytes(payload, _keystream(seed, len(payload)))
            position_changed_bytes = 0
            touched_bytes = len(payload)
        elif self.mode == "sparse-xor-shuffle":
            transformed, position_changed_bytes, touched_bytes = self._sparse_xor_shuffle(payload, ctx)
        elif self.mode == "prefix-xor-shuffle":
            transformed, position_changed_bytes, touched_bytes = self._prefix_xor_shuffle(payload, ctx)
        elif self.mode == "prefix-swap-xor":
            transformed, position_changed_bytes, touched_bytes = self._prefix_swap_xor(payload, ctx)
        elif self.mode == "sparse-pad":
            transformed, position_changed_bytes, touched_bytes = self._sparse_pad(payload, ctx)
        else:
            transformed = self._substitute(payload, ctx)
            position_changed_bytes = 0
            touched_bytes = len(payload)

        if self.mode in {
            "xor",
            "byte-sub",
            "identity",
            "sparse-xor-shuffle",
            "prefix-xor-shuffle",
            "prefix-swap-xor",
            "sparse-pad",
        }:
            final = transformed
            extra_position_changed_bytes = position_changed_bytes
            extra_touched_bytes = touched_bytes
        else:
            final, extra_position_changed_bytes = self._shuffle_with_stats(transformed, ctx)
            extra_touched_bytes = max(touched_bytes, extra_position_changed_bytes)

        metadata = PerturbationMetadata(
            payload_length=len(payload),
            value_changed_bytes=sum(int(a != b) for a, b in zip(payload, final)),
            position_changed_bytes=extra_position_changed_bytes,
            touched_bytes=extra_touched_bytes,
        )
        return final, metadata

    def inverse(self, payload: bytes, ctx: PacketContext) -> bytes:
        unshuffled = payload
        if self.mode in {"xor-shuffle", "byte-sub-shuffle"}:
            unshuffled = self._unshuffle(payload, ctx)
        elif self.mode == "sparse-xor-shuffle":
            unshuffled = self._inverse_sparse_shuffle(payload, ctx)
        elif self.mode == "prefix-xor-shuffle":
            unshuffled = self._inverse_prefix_shuffle(payload, ctx)
        elif self.mode == "prefix-swap-xor":
            return self._inverse_prefix_swap_xor(payload, ctx)
        elif self.mode == "sparse-pad":
            raise ValueError("sparse-pad is a non-reversible baseline and cannot be restored")
        elif self.mode == "identity":
            return payload
        if self.mode in {"xor", "xor-shuffle"}:
            seed = _derive_seed(self.key, ctx, b"xor")
            return _xor_bytes(unshuffled, _keystream(seed, len(unshuffled)))
        if self.mode == "sparse-xor-shuffle":
            return self._inverse_sparse_xor(unshuffled, ctx)
        if self.mode == "prefix-xor-shuffle":
            return self._inverse_prefix_xor(unshuffled, ctx)
        return self._inverse_substitute(unshuffled, ctx)

    def _shuffle(self, payload: bytes, ctx: PacketContext) -> bytes:
        shuffled, _ = self._shuffle_with_stats(payload, ctx)
        return shuffled

    def _shuffle_with_stats(self, payload: bytes, ctx: PacketContext) -> tuple[bytes, int]:
        full_block_count = len(payload) // self.block_size
        if full_block_count <= 1:
            return payload, 0
        seed = _derive_seed(self.key, ctx, b"perm")
        order = _build_permutation(full_block_count, seed)
        changed_blocks = sum(int(source != target) for source, target in enumerate(order))
        moved_bytes = changed_blocks * self.block_size
        return _permute_blocks(payload, self.block_size, order), moved_bytes

    def _unshuffle(self, payload: bytes, ctx: PacketContext) -> bytes:
        full_block_count = len(payload) // self.block_size
        if full_block_count <= 1:
            return payload
        seed = _derive_seed(self.key, ctx, b"perm")
        order = _build_permutation(full_block_count, seed)
        inverse = _invert_permutation(order)
        return _permute_blocks(payload, self.block_size, inverse)

    def _substitute(self, payload: bytes, ctx: PacketContext) -> bytes:
        seed = _derive_seed(self.key, ctx, b"sub")
        forward, _ = _build_byte_substitution(seed)
        return bytes(forward[byte] for byte in payload)

    def _inverse_substitute(self, payload: bytes, ctx: PacketContext) -> bytes:
        seed = _derive_seed(self.key, ctx, b"sub")
        _, inverse = _build_byte_substitution(seed)
        return bytes(inverse[byte] for byte in payload)

    def _selected_blocks(self, payload: bytes, ctx: PacketContext) -> list[int]:
        full_block_count = len(payload) // self.block_size
        if full_block_count <= 0 or self.edit_fraction <= 0.0:
            return []
        selected_count = max(1, int(round(full_block_count * self.edit_fraction)))
        seed = _derive_seed(self.key, ctx, b"sparse-select")
        return _sample_k_indices(full_block_count, selected_count, seed)

    def _prefix_blocks(self, payload: bytes) -> list[int]:
        full_block_count = len(payload) // self.block_size
        if full_block_count <= 0 or self.edit_fraction <= 0.0:
            return []
        selected_count = max(1, int(round(full_block_count * self.edit_fraction)))
        selected_count = min(selected_count, full_block_count)
        return list(range(selected_count))

    def _paired_prefix_blocks(self, payload: bytes) -> tuple[list[int], list[int], int]:
        full_block_count = len(payload) // self.block_size
        if full_block_count <= 1 or self.edit_fraction <= 0.0:
            return [], [], 0
        selected_count = max(2, int(round(full_block_count * self.edit_fraction)))
        selected_count = min(selected_count, full_block_count)
        pair_count = selected_count // 2
        pair_count = min(pair_count, full_block_count // 2)
        if pair_count <= 0:
            return [], [], 0
        prefix_indices = list(range(pair_count))
        carrier_indices = list(range(full_block_count - pair_count, full_block_count))
        touched_blocks = pair_count * 2
        return prefix_indices, carrier_indices, touched_blocks

    def _sparse_xor_shuffle(
        self,
        payload: bytes,
        ctx: PacketContext,
    ) -> tuple[bytes, int, int]:
        selected_blocks = self._selected_blocks(payload, ctx)
        if not selected_blocks:
            return payload, 0, 0

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        xor_seed = _derive_seed(self.key, ctx, b"sparse-xor")
        for block_index in selected_blocks:
            start = block_index * self.block_size
            keystream = _keystream(xor_seed + start.to_bytes(4, "big"), self.block_size)
            blocks[block_index] = bytearray(
                byte ^ mask for byte, mask in zip(blocks[block_index], keystream)
            )

        perm_seed = _derive_seed(self.key, ctx, b"sparse-perm")
        local_order = list(range(len(selected_blocks)))
        rng = random.Random(int.from_bytes(perm_seed[:16], byteorder="big", signed=False))
        rng.shuffle(local_order)

        shuffled_blocks = blocks[:]
        changed_blocks = 0
        for source_pos, target_pos in enumerate(local_order):
            source_block = selected_blocks[source_pos]
            target_block = selected_blocks[target_pos]
            shuffled_blocks[target_block] = blocks[source_block]
            if source_block != target_block:
                changed_blocks += 1

        transformed = b"".join(bytes(block) for block in shuffled_blocks) + tail
        selected_bytes = len(selected_blocks) * self.block_size
        moved_bytes = changed_blocks * self.block_size
        touched_bytes = max(selected_bytes, moved_bytes)
        return transformed, moved_bytes, touched_bytes

    def _prefix_xor_shuffle(
        self,
        payload: bytes,
        ctx: PacketContext,
    ) -> tuple[bytes, int, int]:
        selected_blocks = self._prefix_blocks(payload)
        if not selected_blocks:
            return payload, 0, 0

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        xor_seed = _derive_seed(self.key, ctx, b"prefix-xor")
        for block_index in selected_blocks:
            start = block_index * self.block_size
            keystream = _keystream(xor_seed + start.to_bytes(4, "big"), self.block_size)
            blocks[block_index] = bytearray(
                byte ^ mask for byte, mask in zip(blocks[block_index], keystream)
            )

        perm_seed = _derive_seed(self.key, ctx, b"prefix-perm")
        local_order = list(range(len(selected_blocks)))
        rng = random.Random(int.from_bytes(perm_seed[:16], byteorder="big", signed=False))
        rng.shuffle(local_order)

        shuffled_blocks = blocks[:]
        changed_blocks = 0
        for source_pos, target_pos in enumerate(local_order):
            source_block = selected_blocks[source_pos]
            target_block = selected_blocks[target_pos]
            shuffled_blocks[target_block] = blocks[source_block]
            if source_block != target_block:
                changed_blocks += 1

        transformed = b"".join(bytes(block) for block in shuffled_blocks) + tail
        touched_bytes = len(selected_blocks) * self.block_size
        moved_bytes = changed_blocks * self.block_size
        return transformed, moved_bytes, touched_bytes

    def _prefix_swap_xor(
        self,
        payload: bytes,
        ctx: PacketContext,
    ) -> tuple[bytes, int, int]:
        prefix_indices, carrier_indices, touched_blocks = self._paired_prefix_blocks(payload)
        if not prefix_indices:
            return payload, 0, 0

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        transformed_blocks = blocks[:]
        prefix_seed = _derive_seed(self.key, ctx, b"prefix-swap-a")
        carrier_seed = _derive_seed(self.key, ctx, b"prefix-swap-b")
        changed_pairs = 0

        for pair_index, (prefix_index, carrier_index) in enumerate(zip(prefix_indices, carrier_indices)):
            prefix_block = bytes(blocks[prefix_index])
            carrier_block = bytes(blocks[carrier_index])

            prefix_mask = _keystream(prefix_seed + pair_index.to_bytes(4, "big"), self.block_size)
            carrier_mask = _keystream(carrier_seed + pair_index.to_bytes(4, "big"), self.block_size)

            transformed_blocks[prefix_index] = bytearray(
                byte ^ mask for byte, mask in zip(carrier_block, prefix_mask)
            )
            transformed_blocks[carrier_index] = bytearray(
                byte ^ mask for byte, mask in zip(prefix_block, carrier_mask)
            )
            if prefix_index != carrier_index:
                changed_pairs += 2

        transformed = b"".join(bytes(block) for block in transformed_blocks) + tail
        touched_bytes = touched_blocks * self.block_size
        moved_bytes = changed_pairs * self.block_size
        return transformed, moved_bytes, touched_bytes

    def _inverse_sparse_shuffle(self, payload: bytes, ctx: PacketContext) -> bytes:
        selected_blocks = self._selected_blocks(payload, ctx)
        if not selected_blocks:
            return payload

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            payload[index * self.block_size : (index + 1) * self.block_size]
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        perm_seed = _derive_seed(self.key, ctx, b"sparse-perm")
        local_order = list(range(len(selected_blocks)))
        rng = random.Random(int.from_bytes(perm_seed[:16], byteorder="big", signed=False))
        rng.shuffle(local_order)

        restored_blocks = list(blocks)
        for source_pos, target_pos in enumerate(local_order):
            source_block = selected_blocks[source_pos]
            target_block = selected_blocks[target_pos]
            restored_blocks[source_block] = blocks[target_block]

        return b"".join(restored_blocks) + tail

    def _inverse_sparse_xor(self, payload: bytes, ctx: PacketContext) -> bytes:
        selected_blocks = self._selected_blocks(payload, ctx)
        if not selected_blocks:
            return payload

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        xor_seed = _derive_seed(self.key, ctx, b"sparse-xor")
        for block_index in selected_blocks:
            start = block_index * self.block_size
            keystream = _keystream(xor_seed + start.to_bytes(4, "big"), self.block_size)
            blocks[block_index] = bytearray(
                byte ^ mask for byte, mask in zip(blocks[block_index], keystream)
            )

        return b"".join(bytes(block) for block in blocks) + tail

    def _inverse_prefix_shuffle(self, payload: bytes, ctx: PacketContext) -> bytes:
        selected_blocks = self._prefix_blocks(payload)
        if not selected_blocks:
            return payload

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            payload[index * self.block_size : (index + 1) * self.block_size]
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        perm_seed = _derive_seed(self.key, ctx, b"prefix-perm")
        local_order = list(range(len(selected_blocks)))
        rng = random.Random(int.from_bytes(perm_seed[:16], byteorder="big", signed=False))
        rng.shuffle(local_order)

        restored_blocks = list(blocks)
        for source_pos, target_pos in enumerate(local_order):
            source_block = selected_blocks[source_pos]
            target_block = selected_blocks[target_pos]
            restored_blocks[source_block] = blocks[target_block]

        return b"".join(restored_blocks) + tail

    def _inverse_prefix_xor(self, payload: bytes, ctx: PacketContext) -> bytes:
        selected_blocks = self._prefix_blocks(payload)
        if not selected_blocks:
            return payload

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        xor_seed = _derive_seed(self.key, ctx, b"prefix-xor")
        for block_index in selected_blocks:
            start = block_index * self.block_size
            keystream = _keystream(xor_seed + start.to_bytes(4, "big"), self.block_size)
            blocks[block_index] = bytearray(
                byte ^ mask for byte, mask in zip(blocks[block_index], keystream)
            )

        return b"".join(bytes(block) for block in blocks) + tail

    def _inverse_prefix_swap_xor(self, payload: bytes, ctx: PacketContext) -> bytes:
        prefix_indices, carrier_indices, _ = self._paired_prefix_blocks(payload)
        if not prefix_indices:
            return payload

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        restored_blocks = blocks[:]
        prefix_seed = _derive_seed(self.key, ctx, b"prefix-swap-a")
        carrier_seed = _derive_seed(self.key, ctx, b"prefix-swap-b")

        for pair_index, (prefix_index, carrier_index) in enumerate(zip(prefix_indices, carrier_indices)):
            prefix_mask = _keystream(prefix_seed + pair_index.to_bytes(4, "big"), self.block_size)
            carrier_mask = _keystream(carrier_seed + pair_index.to_bytes(4, "big"), self.block_size)

            transformed_prefix = bytes(blocks[prefix_index])
            transformed_carrier = bytes(blocks[carrier_index])

            restored_blocks[prefix_index] = bytearray(
                byte ^ mask for byte, mask in zip(transformed_carrier, carrier_mask)
            )
            restored_blocks[carrier_index] = bytearray(
                byte ^ mask for byte, mask in zip(transformed_prefix, prefix_mask)
            )

        return b"".join(bytes(block) for block in restored_blocks) + tail

    def _sparse_pad(
        self,
        payload: bytes,
        ctx: PacketContext,
    ) -> tuple[bytes, int, int]:
        selected_blocks = self._selected_blocks(payload, ctx)
        if not selected_blocks:
            return payload, 0, 0

        block_count = len(payload) // self.block_size
        full_size = block_count * self.block_size
        blocks = [
            bytearray(payload[index * self.block_size : (index + 1) * self.block_size])
            for index in range(block_count)
        ]
        tail = payload[full_size:]

        pad_seed = _derive_seed(self.key, ctx, b"pad-byte")
        pad_byte = pad_seed[0]

        for block_index in selected_blocks:
            blocks[block_index] = bytearray([pad_byte] * self.block_size)

        touched_bytes = len(selected_blocks) * self.block_size
        transformed = b"".join(bytes(block) for block in blocks) + tail
        return transformed, 0, touched_bytes
