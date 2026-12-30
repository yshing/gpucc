#pragma once
#include <stdint.h>
#include <stddef.h>

// GPU-parallel scan, reduce, and stable radix sort primitives on Metal
// (drop-in replacements for cub::DeviceScan, cub::DeviceReduce, cub::DeviceRadixSort)

void metal_exclusive_sum_u32(const uint32_t* d_in, uint32_t* d_out, uint32_t n);
void metal_exclusive_sum_u64(const uint64_t* d_in, uint64_t* d_out, uint32_t n);
void metal_exclusive_scan_dfa(const uint64_t* d_in, uint64_t* d_out, uint32_t n);

void metal_reduce_sum_u32(const uint32_t* d_in, uint32_t* d_out, uint32_t n);
void metal_reduce_sum_u64(const uint64_t* d_in, uint64_t* d_out, uint32_t n);

void metal_radix_sort_keys_u32(
    const uint32_t* d_keys_in, uint32_t* d_keys_out, uint32_t n,
    int begin_bit = 0, int end_bit = 32);

void metal_radix_sort_keys_u64(
    const uint64_t* d_keys_in, uint64_t* d_keys_out, uint32_t n,
    int begin_bit = 0, int end_bit = 64);

void metal_radix_sort_pairs_u32(
    const uint32_t* d_keys_in, uint32_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    uint32_t n, bool descending = false,
    int begin_bit = 0, int end_bit = 32);

void metal_radix_sort_pairs_u64(
    const uint64_t* d_keys_in, uint64_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    uint32_t n, bool descending = false,
    int begin_bit = 0, int end_bit = 64);
