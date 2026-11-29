#include <metal_stdlib>
using namespace metal;

struct FlexDD {
  float hi;
  float lo;
  float tail;
};

struct FlexProjection53 {
  float hi;
  float mid;
  float low;
};

struct FlexDD3 {
  FlexDD x, y, z;
};

static inline FlexDD flex_dd(float value) {
  return FlexDD{value, 0.0f, 0.0f};
}

static inline FlexDD flex_dd_neg(FlexDD value) {
  return FlexDD{-value.hi, -value.lo, -value.tail};
}

static inline bool flex_float_is_subnormal(float value) {
  uint bits = as_type<uint>(value);
  return (bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u;
}

static inline float flex_float_scalbn(float value, int shift) {
  uint bits = as_type<uint>(value), sign = bits & 0x80000000u;
  int exponent = int((bits >> 23) & 255u);
  uint mantissa = bits & 0x007fffffu;
  if (exponent == 255 || (exponent == 0 && mantissa == 0u)) return value;
  if (exponent == 0) {
    int normalize = int(clz(mantissa)) - 8;
    mantissa <<= normalize;
    exponent = 1 - normalize;
  } else {
    mantissa |= 0x00800000u;
  }
  exponent += shift;
  if (exponent >= 255) return as_type<float>(sign | 0x7f800000u);
  if (exponent > 0)
    return as_type<float>(sign | (uint(exponent) << 23) | (mantissa & 0x007fffffu));
  int right = 1 - exponent;
  if (right > 24) return as_type<float>(sign);
  uint rounded = mantissa >> right;
  uint discarded = mantissa & ((1u << right) - 1u), halfway = 1u << (right - 1);
  if (discarded > halfway || (discarded == halfway && (rounded & 1u))) rounded++;
  return as_type<float>(sign | rounded);
}

static inline int flex_float_exponent(float value) {
  uint bits = as_type<uint>(value) & 0x7fffffffu;
  int exponent = int(bits >> 23);
  if (exponent == 0) {
    uint mantissa = bits & 0x007fffffu;
    return mantissa == 0u ? 0 : -125 - (int(clz(mantissa)) - 8);
  }
  return exponent - 126;
}

static inline FlexDD flex_dd_scalbn(FlexDD value, int shift) {
  return FlexDD{flex_float_scalbn(value.hi, shift),
                flex_float_scalbn(value.lo, shift),
                flex_float_scalbn(value.tail, shift)};
}

static __attribute__((noinline)) int flex_expansion_add(
    thread float* expansion, int count, float value,
    thread float* scratch) {
  int out_count = 0;
  if (flex_float_is_subnormal(value)) scratch[out_count++] = value;
  for (int i = 0; i < count; i++) {
    if (flex_float_is_subnormal(expansion[i]))
      scratch[out_count++] = expansion[i];
  }
  float q = flex_float_is_subnormal(value) ? 0.0f : value;
  for (int i = 0; i < count; i++) {
    float component = expansion[i];
    if (flex_float_is_subnormal(component)) continue;
    float sum = q + component;
    float virtual_component = sum - q;
    float error = (q - (sum - virtual_component)) + (component - virtual_component);
    if (error != 0.0f) scratch[out_count++] = error;
    q = sum;
  }
  if (q != 0.0f || out_count == 0) scratch[out_count++] = q;
  for (int i = 0; i < out_count; i++) expansion[i] = scratch[i];
  return out_count;
}

static __attribute__((noinline)) int flex_expansion_sign(
    thread const float* expansion, int count) {
  int subnormal_sum = 0;
  for (int i = count - 1; i >= 0; i--) {
    uint bits = as_type<uint>(expansion[i]);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u) continue;
    if ((magnitude & 0x7f800000u) == 0u) {
      int mantissa = int(magnitude & 0x007fffffu);
      subnormal_sum += (bits & 0x80000000u) ? -mantissa : mantissa;
      continue;
    }
    return (bits & 0x80000000u) ? -1 : 1;
  }
  return (subnormal_sum > 0) - (subnormal_sum < 0);
}

static __attribute__((noinline)) int flex_expansion_compare_value(
    thread const float* expansion, int count, float value) {
  thread float work[32];
  thread float scratch[32];
  int work_count = 0;
  for (int i = 0; i < count; i++) {
    work_count = flex_expansion_add(work, work_count, expansion[i], scratch);
  }
  work_count = flex_expansion_add(work, work_count, -value, scratch);
  return flex_expansion_sign(work, work_count);
}

static __attribute__((noinline)) FlexProjection53 flex_expansion_round53(
    thread const float* expansion, int count) {
  FlexProjection53 result = FlexProjection53{0.0f, 0.0f, 0.0f};
  if (count <= 0) return result;
  result.hi = 0.0f;
  for (int i = count - 1; i >= 0; i--) result.hi += expansion[i];
  if (count == 1) return result;
  thread float tail[32];
  thread float tail_scratch[32];
  int tail_count = 0;
  for (int i = 0; i < count; i++)
    tail_count = flex_expansion_add(tail, tail_count, expansion[i], tail_scratch);
  tail_count = flex_expansion_add(tail, tail_count, -result.hi, tail_scratch);
  int exponent = 0;
  float significand = frexp(fabs(result.hi), exponent);
  int tail_sign = flex_expansion_sign(tail, tail_count);
  bool toward_zero = (result.hi > 0.0f && tail_sign < 0)
                     || (result.hi < 0.0f && tail_sign > 0);
  if (significand == 0.5f && toward_zero) exponent -= 1;
  int quantum_exp = exponent - 53;
  thread float residual[32];
  thread float scratch[32];
  int residual_count = 0;
  float estimate = 0.0f;
  for (int i = 0; i < tail_count; i++) {
    float scaled = ldexp(tail[i], -quantum_exp);
    residual_count = flex_expansion_add(residual, residual_count,
                                        tail[i], scratch);
    estimate += scaled;
  }
  float step_hi = rint(estimate);
  residual_count = flex_expansion_add(
      residual, residual_count, -ldexp(step_hi, quantum_exp), scratch);
  float residual_estimate = 0.0f;
  for (int i = residual_count - 1; i >= 0; i--)
    residual_estimate += ldexp(residual[i], -quantum_exp);
  float lower = floor(residual_estimate);
  if (flex_expansion_compare_value(
          residual, residual_count, ldexp(lower, quantum_exp)) < 0)
    lower -= 1.0f;
  if (flex_expansion_compare_value(
          residual, residual_count, ldexp(lower + 1.0f, quantum_exp)) >= 0)
    lower += 1.0f;
  int half_cmp = flex_expansion_compare_value(
      residual, residual_count, ldexp(lower + 0.5f, quantum_exp));
  bool tie_even = ((int(step_hi) + int(lower)) & 1) == 0;
  float step_lo = (half_cmp < 0 ? lower
                    : (half_cmp > 0 ? lower + 1.0f
                       : (tie_even ? lower : lower + 1.0f)));
  result.mid = ldexp(step_hi, quantum_exp);
  result.low = ldexp(step_lo, quantum_exp);
  return result;
}

static inline int flex_projection53_compare(FlexProjection53 a,
                                            FlexProjection53 b) {
  thread float expansion[32];
  thread float scratch[32];
  int count = 0;
  count = flex_expansion_add(expansion, count, -b.low, scratch);
  count = flex_expansion_add(expansion, count, -b.mid, scratch);
  count = flex_expansion_add(expansion, count, -b.hi, scratch);
  count = flex_expansion_add(expansion, count, a.low, scratch);
  count = flex_expansion_add(expansion, count, a.mid, scratch);
  count = flex_expansion_add(expansion, count, a.hi, scratch);
  return flex_expansion_sign(expansion, count);
}

static __attribute__((noinline)) int flex_dd_compare_exact(
    FlexDD a, FlexDD b) {
  return flex_projection53_compare(
      FlexProjection53{a.hi, a.lo, a.tail},
      FlexProjection53{b.hi, b.lo, b.tail});
}

static inline int flex_dd_compare(FlexDD a, FlexDD b) {
  return flex_dd_compare_exact(a, b);
}

static inline FlexDD flex_dd_from_projection53(FlexProjection53 value) {
  return FlexDD{value.hi, value.mid, value.low};
}

static inline FlexProjection53 flex_dd_product53(FlexDD a, FlexDD b) {
  if (((as_type<uint>(a.hi) | as_type<uint>(a.lo) | as_type<uint>(a.tail))
        & 0x7fffffffu) == 0u
      || ((as_type<uint>(b.hi) | as_type<uint>(b.lo) | as_type<uint>(b.tail))
        & 0x7fffffffu) == 0u) {
    uint sign = (as_type<uint>(a.hi) ^ as_type<uint>(b.hi)) & 0x80000000u;
    return FlexProjection53{as_type<float>(sign), 0.0f, 0.0f};
  }
  int a_shift = 20 - flex_float_exponent(a.hi);
  int b_shift = 20 - flex_float_exponent(b.hi);
  a = flex_dd_scalbn(a, a_shift);
  b = flex_dd_scalbn(b, b_shift);
  thread float expansion[32];
  thread float scratch[32];
  int count = 0;
  float p = a.hi * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.hi, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.hi * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.lo, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.lo * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.hi, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.hi * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.tail, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.lo * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.lo, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.lo * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.tail, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.tail * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.hi, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.tail * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.lo, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  p = a.tail * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.tail, -p), scratch);
  count = flex_expansion_add(expansion, count, p, scratch);
  FlexProjection53 rounded = flex_expansion_round53(expansion, count);
  int undo = -a_shift - b_shift;
  return FlexProjection53{flex_float_scalbn(rounded.hi, undo),
                          flex_float_scalbn(rounded.mid, undo),
                          flex_float_scalbn(rounded.low, undo)};
}

static inline FlexDD flex_dd_source_add(FlexDD a, FlexDD b) {
  thread float expansion[32];
  thread float scratch[32];
  int count = 0;
  count = flex_expansion_add(expansion, count, a.lo, scratch);
  count = flex_expansion_add(expansion, count, a.tail, scratch);
  count = flex_expansion_add(expansion, count, a.hi, scratch);
  count = flex_expansion_add(expansion, count, b.lo, scratch);
  count = flex_expansion_add(expansion, count, b.tail, scratch);
  count = flex_expansion_add(expansion, count, b.hi, scratch);
  return flex_dd_from_projection53(flex_expansion_round53(expansion, count));
}

static inline FlexDD flex_dd_source_sub(FlexDD a, FlexDD b) {
  return flex_dd_source_add(a, flex_dd_neg(b));
}

static inline FlexDD flex_dd_source_mul(FlexDD a, FlexDD b) {
  return flex_dd_from_projection53(flex_dd_product53(a, b));
}

static __attribute__((noinline)) FlexDD flex_dd_source_fma(
    FlexDD a, FlexDD b, FlexDD c) {
  if (((as_type<uint>(a.hi) | as_type<uint>(a.lo) | as_type<uint>(a.tail))
        & 0x7fffffffu) == 0u
      || ((as_type<uint>(b.hi) | as_type<uint>(b.lo) | as_type<uint>(b.tail))
        & 0x7fffffffu) == 0u) return c;
  int a_exponent = flex_float_exponent(a.hi);
  int b_exponent = flex_float_exponent(b.hi);
  int c_exponent = flex_float_exponent(c.hi);
  int product_exponent = a_exponent + b_exponent;
  int result_exponent = (as_type<uint>(c.hi) & 0x7fffffffu) == 0u
      ? product_exponent : max(product_exponent, c_exponent);
  int shift = 40 - result_exponent;
  int a_shift = 20 - a_exponent;
  a = flex_dd_scalbn(a, a_shift);
  b = flex_dd_scalbn(b, shift - a_shift);
  c = flex_dd_scalbn(c, shift);
  thread float expansion[32];
  thread float scratch[32];
  int count = 0;
  float product = a.hi * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.hi, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.hi * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.lo, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.lo * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.hi, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.hi * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.hi, b.tail, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.lo * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.lo, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.lo * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.lo, b.tail, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.tail * b.hi;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.hi, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.tail * b.lo;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.lo, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  product = a.tail * b.tail;
  count = flex_expansion_add(expansion, count, fma(a.tail, b.tail, -product), scratch);
  count = flex_expansion_add(expansion, count, product, scratch);
  count = flex_expansion_add(expansion, count, c.tail, scratch);
  count = flex_expansion_add(expansion, count, c.lo, scratch);
  count = flex_expansion_add(expansion, count, c.hi, scratch);
  return flex_dd_scalbn(
      flex_dd_from_projection53(flex_expansion_round53(expansion, count)), -shift);
}

static inline FlexDD flex_dd_source_dot3(FlexDD3 a, FlexDD3 b) {
  FlexDD y = flex_dd_source_mul(a.y, b.y);
  FlexDD xy = flex_dd_source_fma(a.x, b.x, y);
  return flex_dd_source_fma(a.z, b.z, xy);
}

static inline FlexDD3 flex_dd3_source_sub(FlexDD3 a, FlexDD3 b) {
  return FlexDD3{flex_dd_source_sub(a.x, b.x),
                 flex_dd_source_sub(a.y, b.y),
                 flex_dd_source_sub(a.z, b.z)};
}

static inline FlexDD bvh_load_vert_axis(
    device const float* flexvert_xpos_pair,
    int world, int nflexvert, int vert, int axis) {
  int hi_off = ((world * 3 + 0) * nflexvert + vert) * 3 + axis;
  int lo_off = ((world * 3 + 1) * nflexvert + vert) * 3 + axis;
  int tail_off = ((world * 3 + 2) * nflexvert + vert) * 3 + axis;
  return FlexDD{flexvert_xpos_pair[hi_off],
                flexvert_xpos_pair[lo_off],
                flexvert_xpos_pair[tail_off]};
}

static inline FlexDD bvh_load_aabb_word(
    device const float* bvh_aabb_words,
    int world, int total_bvh_nodes, int local_node, int comp) {
  int base = (((world * total_bvh_nodes + local_node) * 6) + comp) * 3;
  return FlexDD{bvh_aabb_words[base + 0],
                bvh_aabb_words[base + 1],
                bvh_aabb_words[base + 2]};
}

static inline void bvh_store_aabb_word(
    device float* bvh_aabb_words,
    int world, int total_bvh_nodes, int local_node, int comp, FlexDD value) {
  int base = (((world * total_bvh_nodes + local_node) * 6) + comp) * 3;
  bvh_aabb_words[base + 0] = value.hi;
  bvh_aabb_words[base + 1] = value.lo;
  bvh_aabb_words[base + 2] = value.tail;
}

static inline bool flex_bvh_filter_box(
    device const float* bvh_aabb_words,
    int world, int total_bvh_nodes,
    int local_node1, int local_node2, FlexDD margin) {
  for (int k = 0; k < 3; ++k) {
    FlexDD c1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node1, k);
    FlexDD s1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node1, k + 3);
    FlexDD c2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node2, k);
    FlexDD s2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node2, k + 3);
    FlexDD upper1 = flex_dd_source_add(flex_dd_source_add(c1, s1), margin);
    FlexDD lower2 = flex_dd_source_sub(c2, s2);
    if (flex_dd_compare(upper1, lower2) < 0) return true;
  }
  for (int k = 0; k < 3; ++k) {
    FlexDD c1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node1, k);
    FlexDD s1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node1, k + 3);
    FlexDD c2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node2, k);
    FlexDD s2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, local_node2, k + 3);
    FlexDD upper2 = flex_dd_source_add(flex_dd_source_add(c2, s2), margin);
    FlexDD lower1 = flex_dd_source_sub(c1, s1);
    if (flex_dd_compare(upper2, lower1) < 0) return true;
  }
  return false;
}

// Dynamic BVH refit (mj_flex + mj_updateDynamicBVH) and mj_collideTree +
// filterFlexContacts for cross-flex midphase groups in pinned MuJoCo 3.10.0.
kernel void flex_bvh_select(
    device const int* raw_active [[buffer(0)]],
    device const float* distance [[buffer(1)]],
    device const float* contact_pos [[buffer(2)]],
    device const float* contact_pos_low_tail [[buffer(3)]],
    device const float* flexvert_xpos_pair [[buffer(4)]],
    device const float* radius_hi [[buffer(5)]],
    device const float* radius_midlow [[buffer(6)]],
    device const int* candidate_group [[buffer(7)]],
    device const int* flex_elem [[buffer(8)]],
    device const int* flex_meta [[buffer(9)]],
    device const int* bvh_node_meta [[buffer(10)]],
    device const int* bvh_group_meta [[buffer(11)]],
    device const float* bvh_group_margin [[buffer(12)]],
    device const int* pair_slot_map [[buffer(13)]],
    constant int* dims [[buffer(14)]],
    device int* source_active [[buffer(15)]],
    device bool* raw_active_mask [[buffer(16)]],
    device bool* filtered_active [[buffer(17)]],
    device int* permutation [[buffer(18)]],
    device int* selected_position [[buffer(19)]],
    device float* min_distance_words [[buffer(20)]],
    device float* bvh_aabb_words [[buffer(21)]],
    device int* bvh_stack [[buffer(22)]],
    uint world_u [[thread_position_in_grid]]) {
  int batch = dims[0];
  int nslot = dims[1];
  int nflexvert = dims[2];
  int n_used_flex = dims[3];
  int n_bvh_groups = dims[4];
  int maxkeep = dims[5];
  int initialize_all = dims[6];
  int total_bvh_nodes = dims[7];
  int max_bvh_stack = dims[8];
  int world = int(world_u);
  if (world >= batch) return;
  if (dims[9 + world] == 0) return;

  int perm_base = world * nslot;
  if (initialize_all != 0) {
    for (int slot = 0; slot < nslot; ++slot) {
      int index = perm_base + slot;
      source_active[index] = raw_active[index];
      raw_active_mask[index] = (raw_active[index] != 0);
      filtered_active[index] = 0;
    }
  }

  // 1. Refit dynamic BVH (mj_flex leaf AABBs + mj_updateDynamicBVH) per world.
  for (int uf = 0; uf < n_used_flex; ++uf) {
    int flex_id = flex_meta[7 * uf + 0];
    int dim = flex_meta[7 * uf + 1];
    int vertadr = flex_meta[7 * uf + 2];
    int elemnum = flex_meta[7 * uf + 3];
    int elemdataadr = flex_meta[7 * uf + 4];
    int bvh_local_adr = flex_meta[7 * uf + 5];
    int bvhnum = flex_meta[7 * uf + 6];
    FlexDD rad = FlexDD{radius_hi[flex_id],
                        radius_midlow[2 * flex_id + 0],
                        radius_midlow[2 * flex_id + 1]};

    for (int i = 0; i < bvhnum; ++i) {
      int meta_off = 3 * (bvh_local_adr + i);
      int nodeid = bvh_node_meta[meta_off + 2];
      if (nodeid < 0 || nodeid >= elemnum) continue;
      int edata_off = elemdataadr + nodeid * (dim + 1);
      int v0 = vertadr + flex_elem[edata_off + 0];
      FlexDD xmin[3], xmax[3];
      for (int j = 0; j < 3; ++j) {
        FlexDD val = bvh_load_vert_axis(flexvert_xpos_pair, world, nflexvert, v0, j);
        xmin[j] = val;
        xmax[j] = val;
      }
      for (int k = 1; k <= dim; ++k) {
        int vk = vertadr + flex_elem[edata_off + k];
        for (int j = 0; j < 3; ++j) {
          FlexDD val = bvh_load_vert_axis(flexvert_xpos_pair, world, nflexvert, vk, j);
          if (flex_dd_compare(val, xmin[j]) < 0) xmin[j] = val;
          if (flex_dd_compare(val, xmax[j]) > 0) xmax[j] = val;
        }
      }
      for (int j = 0; j < 3; ++j) {
        FlexDD center = flex_dd_scalbn(flex_dd_source_add(xmax[j], xmin[j]), -1);
        FlexDD halfspan = flex_dd_scalbn(flex_dd_source_sub(xmax[j], xmin[j]), -1);
        FlexDD size = flex_dd_source_add(halfspan, rad);
        bvh_store_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + i, j, center);
        bvh_store_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + i, j + 3, size);
      }
    }

    for (int i = bvhnum - 1; i >= 0; --i) {
      int meta_off = 3 * (bvh_local_adr + i);
      int nodeid = bvh_node_meta[meta_off + 2];
      if (nodeid >= 0) continue;
      int c1 = bvh_node_meta[meta_off + 0];
      int c2 = bvh_node_meta[meta_off + 1];
      if (c1 < 0 || c2 < 0) continue;
      for (int j = 0; j < 3; ++j) {
        FlexDD c1_ctr = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + c1, j);
        FlexDD c1_sz = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + c1, j + 3);
        FlexDD c2_ctr = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + c2, j);
        FlexDD c2_sz = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + c2, j + 3);
        FlexDD lo1 = flex_dd_source_sub(c1_ctr, c1_sz);
        FlexDD lo2 = flex_dd_source_sub(c2_ctr, c2_sz);
        FlexDD xmin_j = (flex_dd_compare(lo1, lo2) < 0) ? lo1 : lo2;
        FlexDD hi1 = flex_dd_source_add(c1_ctr, c1_sz);
        FlexDD hi2 = flex_dd_source_add(c2_ctr, c2_sz);
        FlexDD xmax_j = (flex_dd_compare(hi1, hi2) > 0) ? hi1 : hi2;
        bvh_store_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + i, j,
                            flex_dd_scalbn(flex_dd_source_add(xmax_j, xmin_j), -1));
        bvh_store_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh_local_adr + i, j + 3,
                            flex_dd_scalbn(flex_dd_source_sub(xmax_j, xmin_j), -1));
      }
    }
  }

  // 2. Traverse mj_collideTree and run filterFlexContacts per cross-flex group.
  int stack_base = world * max_bvh_stack * 2;
  for (int bg = 0; bg < n_bvh_groups; ++bg) {
    int group_id = bvh_group_meta[6 * bg + 0];
    int uf1 = bvh_group_meta[6 * bg + 1];
    int uf2 = bvh_group_meta[6 * bg + 2];
    int elemnum2 = bvh_group_meta[6 * bg + 3];
    int pair_map_offset = bvh_group_meta[6 * bg + 4];
    int bvh1_adr = flex_meta[7 * uf1 + 5];
    int bvh2_adr = flex_meta[7 * uf2 + 5];
    FlexDD margin_dd = FlexDD{bvh_group_margin[3 * bg + 0],
                              bvh_group_margin[3 * bg + 1],
                              bvh_group_margin[3 * bg + 2]};

    if (initialize_all == 0) {
      for (int slot = 0; slot < nslot; ++slot) {
        if (candidate_group[slot] == group_id) {
          int index = perm_base + slot;
          source_active[index] = raw_active[index];
          filtered_active[index] = 0;
        }
      }
    }

    int compact_count = 0;
    int nstack = 1;
    bvh_stack[stack_base + 0] = 0;
    bvh_stack[stack_base + 1] = 0;

    while (nstack > 0) {
      nstack--;
      int node1 = bvh_stack[stack_base + 2 * nstack + 0];
      int node2 = bvh_stack[stack_base + 2 * nstack + 1];
      int m1 = 3 * (bvh1_adr + node1);
      int m2 = 3 * (bvh2_adr + node2);
      int c1_0 = bvh_node_meta[m1 + 0];
      int c1_1 = bvh_node_meta[m1 + 1];
      int nodeid1 = bvh_node_meta[m1 + 2];
      int c2_0 = bvh_node_meta[m2 + 0];
      int c2_1 = bvh_node_meta[m2 + 1];
      int nodeid2 = bvh_node_meta[m2 + 2];
      bool isleaf1 = (c1_0 < 0) && (c1_1 < 0);
      bool isleaf2 = (c2_0 < 0) && (c2_1 < 0);

      if (isleaf1 && isleaf2) {
        int map_idx = pair_map_offset + nodeid1 * elemnum2 + nodeid2;
        int slot_start = pair_slot_map[2 * map_idx + 0];
        int slot_span = pair_slot_map[2 * map_idx + 1];
        for (int k = 0; k < slot_span; ++k) {
          int slot = slot_start + k;
          if (!source_active[perm_base + slot]) continue;
          permutation[perm_base + compact_count] = slot;
          selected_position[perm_base + compact_count] = 0;
          min_distance_words[3 * (perm_base + compact_count) + 0] = 1.0e10f;
          min_distance_words[3 * (perm_base + compact_count) + 1] = 0.0f;
          min_distance_words[3 * (perm_base + compact_count) + 2] = 0.0f;
          compact_count++;
        }
        continue;
      }

      if (flex_bvh_filter_box(bvh_aabb_words, world, total_bvh_nodes,
                              bvh1_adr + node1, bvh2_adr + node2, margin_dd)) {
        continue;
      }

      if (!isleaf1 && isleaf2) {
        int ch[2] = {c1_0, c1_1};
        for (int i = 0; i < 2; ++i) {
          if (ch[i] != -1 && nstack < max_bvh_stack) {
            bvh_stack[stack_base + 2 * nstack + 0] = ch[i];
            bvh_stack[stack_base + 2 * nstack + 1] = node2;
            nstack++;
          }
        }
      } else if (isleaf1 && !isleaf2) {
        int ch[2] = {c2_0, c2_1};
        for (int i = 0; i < 2; ++i) {
          if (ch[i] != -1 && nstack < max_bvh_stack) {
            bvh_stack[stack_base + 2 * nstack + 0] = node1;
            bvh_stack[stack_base + 2 * nstack + 1] = ch[i];
            nstack++;
          }
        }
      } else {
        FlexDD a1_0 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 0);
        FlexDD a1_1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 1);
        FlexDD a1_2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 2);
        FlexDD a1_3 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 3);
        FlexDD a1_4 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 4);
        FlexDD a1_5 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh1_adr + node1, 5);
        FlexDD a2_0 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 0);
        FlexDD a2_1 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 1);
        FlexDD a2_2 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 2);
        FlexDD a2_3 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 3);
        FlexDD a2_4 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 4);
        FlexDD a2_5 = bvh_load_aabb_word(bvh_aabb_words, world, total_bvh_nodes, bvh2_adr + node2, 5);

        FlexDD x1 = flex_dd_source_sub(a1_3, a1_0);
        FlexDD y1 = flex_dd_source_sub(a1_4, a1_1);
        FlexDD z1 = flex_dd_source_sub(a1_5, a1_2);
        FlexDD x2 = flex_dd_source_sub(a2_3, a2_0);
        FlexDD y2 = flex_dd_source_sub(a2_4, a2_1);
        FlexDD z2 = flex_dd_source_sub(a2_5, a2_2);

        FlexDD s1 = flex_dd_source_fma(
            z1, x1, flex_dd_source_fma(y1, z1, flex_dd_source_mul(x1, y1)));
        FlexDD s2 = flex_dd_source_fma(
            z2, x2, flex_dd_source_fma(y2, z2, flex_dd_source_mul(x2, y2)));

        if (flex_dd_compare(s1, s2) > 0) {
          int ch[2] = {c1_0, c1_1};
          for (int i = 0; i < 2; ++i) {
            if (ch[i] != -1 && nstack < max_bvh_stack) {
              bvh_stack[stack_base + 2 * nstack + 0] = ch[i];
              bvh_stack[stack_base + 2 * nstack + 1] = node2;
              nstack++;
            }
          }
        } else {
          int ch[2] = {c2_0, c2_1};
          for (int i = 0; i < 2; ++i) {
            if (ch[i] != -1 && nstack < max_bvh_stack) {
              bvh_stack[stack_base + 2 * nstack + 0] = node1;
              bvh_stack[stack_base + 2 * nstack + 1] = ch[i];
              nstack++;
            }
          }
        }
      }
    }

    if (compact_count == 0) continue;
    if (compact_count <= maxkeep) {
      for (int i = 0; i < compact_count; ++i) {
        int slot = permutation[perm_base + i];
        filtered_active[perm_base + slot] = 1;
      }
      continue;
    }

    int nselected = 0;
    int best = 0;
    int b0 = permutation[perm_base];
    int bw0 = (perm_base + b0) * 3, st3 = batch * nslot * 3;
    FlexDD d0_dd = FlexDD{distance[perm_base + b0],
                          contact_pos_low_tail[2 * st3 + bw0],
                          contact_pos_low_tail[3 * st3 + bw0]};
    FlexDD bestdist = flex_dd_neg(d0_dd);
    for (int i = 1; i < compact_count; ++i) {
      int bi = permutation[perm_base + i];
      int bwi = (perm_base + bi) * 3;
      FlexDD di_dd = FlexDD{distance[perm_base + bi],
                            contact_pos_low_tail[2 * st3 + bwi],
                            contact_pos_low_tail[3 * st3 + bwi]};
      FlexDD candidate_dist = flex_dd_neg(di_dd);
      if (flex_dd_compare(candidate_dist, bestdist) > 0) {
        bestdist = candidate_dist;
        best = i;
      }
    }
    while (nselected < maxkeep && best >= 0) {
      selected_position[perm_base + best] = 1;
      int best_slot = permutation[perm_base + best];
      int best_index = perm_base + best_slot;
      int best_words = world * nslot * 3 + best_slot * 3;
      FlexDD3 bestpos_exact = FlexDD3{
          FlexDD{contact_pos[3 * best_index],
                 contact_pos_low_tail[best_words],
                 contact_pos_low_tail[best_words + st3]},
          FlexDD{contact_pos[3 * best_index + 1],
                 contact_pos_low_tail[best_words + 1],
                 contact_pos_low_tail[best_words + st3 + 1]},
          FlexDD{contact_pos[3 * best_index + 2],
                 contact_pos_low_tail[best_words + 2],
                 contact_pos_low_tail[best_words + st3 + 2]}};
      int nextbest = -1;
      FlexDD nextbestdist = flex_dd(-1.0f);
      for (int i = 0; i < compact_count; ++i) {
        if (selected_position[perm_base + i] != 0) continue;
        int slot = permutation[perm_base + i];
        int index = perm_base + slot;
        int position_words = world * nslot * 3 + slot * 3;
        FlexDD3 p_exact = FlexDD3{
            FlexDD{contact_pos[3 * index],
                   contact_pos_low_tail[position_words],
                   contact_pos_low_tail[position_words + st3]},
            FlexDD{contact_pos[3 * index + 1],
                   contact_pos_low_tail[position_words + 1],
                   contact_pos_low_tail[position_words + st3 + 1]},
            FlexDD{contact_pos[3 * index + 2],
                   contact_pos_low_tail[position_words + 2],
                   contact_pos_low_tail[position_words + st3 + 2]}};
        FlexDD3 delta = flex_dd3_source_sub(p_exact, bestpos_exact);
        FlexDD d2 = flex_dd_source_dot3(delta, delta);
        int score_offset = 3 * (perm_base + i);
        FlexDD min_dist = FlexDD{min_distance_words[score_offset],
                                 min_distance_words[score_offset + 1],
                                 min_distance_words[score_offset + 2]};
        if (flex_dd_compare(d2, min_dist) < 0) {
          min_distance_words[score_offset] = d2.hi;
          min_distance_words[score_offset + 1] = d2.lo;
          min_distance_words[score_offset + 2] = d2.tail;
          min_dist = d2;
        }
        if (flex_dd_compare(min_dist, nextbestdist) > 0) {
          nextbestdist = min_dist;
          nextbest = i;
        }
      }
      if (nselected < maxkeep - 1) {
        int old = permutation[perm_base + nselected];
        permutation[perm_base + nselected] = permutation[perm_base + best];
        permutation[perm_base + best] = old;
        if (nextbest == nselected) nextbest = best;
      }
      nselected++;
      best = nextbest;
    }
    for (int i = 0; i < nselected; ++i) {
      int slot = permutation[perm_base + i];
      filtered_active[perm_base + slot] = 1;
    }
  }
}
