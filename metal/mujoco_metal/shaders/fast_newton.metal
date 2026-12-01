// Copyright 2026 The MuJoCo Metal contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Hardware float32 narrowphase, contact Jacobian/reference assembly, and
// SIMD32 threadgroup-SRAM active-compacted primal Newton/CG solver for
// fast_math RL stepping. Compiled after collision_primitives.metal,
// convex_narrowphase.metal, and equality_assembly.metal
// (MUJOCO_METAL_EQUALITY_HELPERS_ONLY).

// Unused SDF forward-declaration stubs (fast_math only activates on non-SDF models).
inline int collide_sdf(
    int t1, float3 p1, float4 q1, float3 sz1,
    float3 p2, float4 q2,
    int gi1, int gi2, int maxn, thread ContactGeom* con,
    device const float* hull, device const int* hull_info) { return 0; }
inline int collide_sdf_cached(
    int t1, float3 p1, float4 q1, float3 sz1,
    float3 p2, float4 q2,
    int gi1, int gi2, int seed_index, int record_base,
    device float* contact_records,
    device const float* hull, device const int* hull_info) { return 0; }
inline int collide_mesh_sdf(
    int gi_mesh, int gi_sdf, float3 pmesh, float4 qmesh,
    float3 psdf, float4 qsdf, thread ContactGeom* con,
    device const float* hull, device const int* hull_info) { return 0; }
inline int collide_mesh_sdf_cached(
    int gi_mesh, int gi_sdf, float3 pmesh, float4 qmesh,
    float3 psdf, float4 qsdf, int maxn, int record_base,
    device float* records, int scratch_base, device float* scratch,
    device const float* hull, device const int* hull_info,
    device const float* geom_pos, device const float* geom_pos_low,
    device const float* geom_pos_tail, device const float* geom_xmat,
    device const float* geom_xmat_low, device const float* geom_xmat_tail,
    int geom_world_offset, int mesh_vertex_count) { return 0; }

inline float fast_impedance_at(device const float* imp, float pos, float margin) {
  float d0 = imp[0];
  float d1 = imp[1];
  float width = imp[2];
  float mid = imp[3];
  float power = imp[4];
  if (d0 == d1 || width <= 1e-15f) return 0.5f * (d0 + d1);
  float x = abs((pos - margin) / width);
  if (x >= 1.0f) return d1;
  if (x <= 0.0f) return d0;
  float y = power == 1.0f ? x : (x <= mid ? pow(x, power) / pow(mid, power - 1.0f)
      : 1.0f - pow(1.0f - x, power) / pow(1.0f - mid, power - 1.0f));
  return d0 + y * (d1 - d0);
}

inline void fast_reference_params(
    device const float* solref, device const float* solimp,
    float pos, float margin, float vel, float diag, bool friction,
    float timestep, bool refsafe, thread float& compliance, thread float& aref) {
  float width = max(1e-15f, solimp[1]);
  float impedance = fast_impedance_at(solimp, pos, margin);
  float r0 = solref[0];
  float r1 = solref[1];
  if (refsafe && r0 > 0.0f) r0 = max(r0, 2.0f * timestep);
  float K = r0 > 0.0f ? 1.0f / max(1e-15f, width * width * r0 * r0 * r1 * r1)
                      : -r0 / max(1e-15f, width * width);
  float B = r1 > 0.0f ? 2.0f / max(1e-15f, width * r0) : -r1 / width;
  if (friction) K = 0.0f;
  compliance = max(1e-15f, (1.0f - impedance) * diag / max(impedance, 1e-15f));
  aref = -B * vel - K * impedance * (pos - margin);
}

inline float fast_elliptic_cost_force_hessian(
    thread const float* residual, device const float* R,
    device const float* friction, int dim, thread float* force,
    thread float* hessian) {
  for (int i = 0; i < 36; ++i) hessian[i] = 0.0f;
  for (int i = 0; i < 6; ++i) force[i] = 0.0f;
  float mu = max(friction[0] * sqrt(max(R[1], 0.0f) / max(R[0], 1e-15f)), 0.0f);
  if (!(mu > 1e-12f)) {
    if (residual[0] < 0.0f) {
      float D = 1.0f / max(R[0], 1e-15f);
      force[0] = -D * residual[0];
      hessian[0] = D;
      return 0.5f * D * residual[0] * residual[0];
    }
    return 0.0f;
  }
  float tangent_sq = 0.0f;
  for (int j = 1; j < dim; ++j) {
    float f = max(friction[j - 1], 0.0f);
    float scaled = f * residual[j];
    tangent_sq += scaled * scaled;
  }
  float tangent = sqrt(max(tangent_sq, 0.0f));
  float normal = residual[0];
  float D[6];
  for (int j = 0; j < 6; ++j) D[j] = j < dim ? 1.0f / max(R[j], 1e-15f) : 0.0f;
  if (tangent <= 0.0f || mu * mu * normal + tangent <= 0.0f) {
    if (mu * mu * normal + tangent <= 0.0f || normal < 0.0f) {
      float cost = 0.0f;
      for (int j = 0; j < dim; ++j) {
        force[j] = -D[j] * residual[j];
        hessian[j * 6 + j] = D[j];
        cost += 0.5f * D[j] * residual[j] * residual[j];
      }
      return cost;
    }
    return 0.0f;
  }
  if (normal >= tangent) return 0.0f;

  float scale = D[0] / (1.0f + mu * mu);
  float gap = normal - tangent;
  force[0] = -scale * gap;
  float a[6];
  for (int j = 0; j < 6; ++j) a[j] = 0.0f;
  for (int j = 1; j < dim; ++j) {
    float f = max(friction[j - 1], 0.0f);
    a[j] = f * f * residual[j];
    force[j] = scale * gap * a[j] / tangent;
  }
  hessian[0] = scale;
  for (int j = 1; j < dim; ++j) {
    hessian[j] = hessian[j * 6] = -scale * a[j] / tangent;
    float fj = max(friction[j - 1], 0.0f);
    for (int k = 1; k < dim; ++k) {
      float second_t = ((j == k ? fj * fj : 0.0f) / tangent)
          - (a[j] * a[k]) / (tangent * tangent * tangent);
      hessian[j * 6 + k] = scale * a[j] * a[k] / (tangent * tangent)
          - scale * gap * second_t;
    }
  }
  return 0.5f * scale * gap * gap;
}

inline int fast_uf_root(device int* parent, int tree, int ntree) {
  while (tree >= 0 && tree < ntree && parent[tree] != tree) {
    parent[tree] = parent[parent[tree]];
    tree = parent[tree];
  }
  return tree;
}

inline void fast_uf_union(device int* parent, device int* used,
                          int a, int b, int ntree) {
  if (a >= 0 && a < ntree) used[a] = 1;
  if (b >= 0 && b < ntree) used[b] = 1;
  if (a < 0 || b < 0 || a >= ntree || b >= ntree) return;
  int ra = fast_uf_root(parent, a, ntree);
  int rb = fast_uf_root(parent, b, ntree);
  if (ra != rb) {
    if (ra < rb) parent[rb] = ra;
    else parent[ra] = rb;
  }
}

kernel void contact_produce_fast_f32(
    device const float* geom_pos [[buffer(0)]],
    device const float* geom_quat [[buffer(1)]],
    device const float* geom_size [[buffer(2)]],
    device const int* geom_type [[buffer(3)]],
    device const float* geom_rbound [[buffer(4)]],
    device const int* pair_geoms [[buffer(5)]],
    device const float* pair_margin_gap [[buffer(6)]],
    device const int* dims [[buffer(7)]],
    device const float* pair_mask [[buffer(8)]],
    device const float* mesh_hull [[buffer(9)]],
    device const int* mesh_hull_info [[buffer(10)]],
    device int* contact_count [[buffer(11)]],
    device float* contact_records [[buffer(12)]],
    uint tid [[thread_position_in_grid]]) {
  int npairs = dims[1];
  int ncontacts_max = dims[2];
  int batch = dims[3];
  int ngeom = dims[6];
  int disable_multiccd = dims[8];
  if (npairs <= 0) return;
  int world = int(tid) / npairs;
  int pair_idx = int(tid) % npairs;
  if (world >= batch || pair_idx >= npairs) return;
  int count_index = world * npairs + pair_idx;
  bool prune = (dims[9] & 1) != 0;
  if (prune && pair_mask[count_index] <= 0.5f) {
    contact_count[count_index] = 0;
    return;
  }
  int a = pair_geoms[pair_idx * 2];
  int b = pair_geoms[pair_idx * 2 + 1];
  int ta = geom_type[a];
  int tb = geom_type[b];
  if (ta == 8 || tb == 8) {
    contact_count[count_index] = 0;
    return;
  }
  int offset = dims[10 + pair_idx];
  int max_con = min(50, dims[10 + pair_idx + 1] - offset);
  if (max_con <= 0 || offset < 0 || offset >= ncontacts_max) {
    contact_count[count_index] = 0;
    return;
  }
  int go = world * ngeom;
  float3 pa = float3(geom_pos[(go + a) * 3], geom_pos[(go + a) * 3 + 1], geom_pos[(go + a) * 3 + 2]);
  float3 pb = float3(geom_pos[(go + b) * 3], geom_pos[(go + b) * 3 + 1], geom_pos[(go + b) * 3 + 2]);
  float4 qa = float4(geom_quat[(go + a) * 4], geom_quat[(go + a) * 4 + 1],
                     geom_quat[(go + a) * 4 + 2], geom_quat[(go + a) * 4 + 3]);
  float4 qb = float4(geom_quat[(go + b) * 4], geom_quat[(go + b) * 4 + 1],
                     geom_quat[(go + b) * 4 + 2], geom_quat[(go + b) * 4 + 3]);
  float3 sza = float3(geom_size[a * 3], geom_size[a * 3 + 1], geom_size[a * 3 + 2]);
  float3 szb = float3(geom_size[b * 3], geom_size[b * 3 + 1], geom_size[b * 3 + 2]);
  float rba = geom_rbound[a];
  float rbb = geom_rbound[b];
  float margin = pair_margin_gap[pair_idx * 2];
  float gap = pair_margin_gap[pair_idx * 2 + 1];

  thread ContactGeom con[50];
  for (int k = 0; k < 50; ++k) {
    con[k].dist = 1e30f;
    con[k].pos = float3(0.0f);
    con[k].normal = float3(0.0f);
    con[k].t1 = float3(0.0f);
    con[k].t2 = float3(0.0f);
  }
  int ncon = collide_pair_without_sdf(
      ta, pa, qa, sza, rba, tb, pb, qb, szb, rbb,
      margin, gap, disable_multiccd, con, a, b,
      mesh_hull, mesh_hull_info, max_con);
  ncon = clamp(ncon, 0, max_con);
  contact_count[count_index] = ncon;
  for (int k = 0; k < ncon; ++k) {
    int slot = offset + k;
    if (slot >= ncontacts_max) break;
    int base = (world * ncontacts_max + slot) * 37 + 12;
    contact_records[base + 0] = con[k].dist;
    contact_records[base + 1] = con[k].pos.x;
    contact_records[base + 2] = con[k].pos.y;
    contact_records[base + 3] = con[k].pos.z;
    contact_records[base + 4] = con[k].normal.x;
    contact_records[base + 5] = con[k].normal.y;
    contact_records[base + 6] = con[k].normal.z;
    contact_records[base + 7] = con[k].t1.x;
    contact_records[base + 8] = con[k].t1.y;
    contact_records[base + 9] = con[k].t1.z;
    contact_records[base + 10] = con[k].t2.x;
    contact_records[base + 11] = con[k].t2.y;
    contact_records[base + 12] = con[k].t2.z;
  }
}

kernel void contact_normal_fast_f32(
    device const int* geom_bodyid [[buffer(0)]],
    device const float* body_pos [[buffer(1)]],
    device const float* body_quat [[buffer(2)]],
    device const float* anchors [[buffer(3)]],
    device const float* axes [[buffer(4)]],
    device const float* qvel [[buffer(5)]],
    device const int* body_parentid [[buffer(6)]],
    device const int* body_jntadr [[buffer(7)]],
    device const int* body_jntnum [[buffer(8)]],
    device const int* jnt_type [[buffer(9)]],
    device const int* jnt_dofadr [[buffer(10)]],
    device const float* body_invweight0 [[buffer(11)]],
    device const int* pair_geoms [[buffer(12)]],
    device const float* pair_margin_gap [[buffer(13)]],
    device const float* pair_solref [[buffer(14)]],
    device const float* pair_solimp [[buffer(15)]],
    device const int* pair_condim [[buffer(16)]],
    device const float* pair_friction [[buffer(17)]],
    device const float* pair_solreffriction [[buffer(18)]],
    device const int* pair_contact_offsets_dims [[buffer(19)]],
    device float* row_data [[buffer(20)]],
    device float* frame [[buffer(21)]],
    device float* jacobian [[buffer(22)]],
    device const float* pair_mask [[buffer(23)]],
    device const int* contact_count [[buffer(24)]],
    device const float* contact_records [[buffer(25)]],
    device float* slot_active_out [[buffer(26)]],
    uint tid [[thread_position_in_grid]]) {
  int nv = pair_contact_offsets_dims[0];
  int npairs = pair_contact_offsets_dims[1];
  int ncontacts_max = pair_contact_offsets_dims[2];
  int batch = pair_contact_offsets_dims[3];
  int nbody = pair_contact_offsets_dims[4];
  int njnt = pair_contact_offsets_dims[5];
  if (npairs <= 0) return;
  int world = int(tid) / npairs;
  int pair_idx = int(tid) % npairs;
  if (uint(world) >= uint(batch) || pair_idx >= npairs) return;

  bool packed_rows = (pair_contact_offsets_dims[9] & 2) != 0;
  bool prune_pairs = (pair_contact_offsets_dims[9] & 1) != 0;
  int offsets_base = 10;
  int offset = pair_contact_offsets_dims[offsets_base + pair_idx];
  int max_con = pair_contact_offsets_dims[offsets_base + pair_idx + 1] - offset;

  int raw_ncon = (prune_pairs && pair_mask[world * npairs + pair_idx] <= 0.5f)
      ? 0 : contact_count[world * npairs + pair_idx];
  int ncon = clamp(raw_ncon, 0, min(50, max_con));

  if (ncon == 0) {
    for (int k = 0; k < max_con; ++k) {
      int slot = offset + k;
      if (slot >= ncontacts_max) break;
      int out = world * ncontacts_max + slot;
      row_data[out * 60] = 0.0f;
      slot_active_out[out] = 0.0f;
      frame[out * 12 + 0] = 0.0f;
      frame[out * 12 + 1] = 0.0f;
      frame[out * 12 + 2] = 0.0f;
    }
    return;
  }

  device float* jacobian_record = jacobian;
  if (packed_rows) {
    device int* header = reinterpret_cast<device int*>(jacobian);
    int stride = header[9];
    if (header[0] != CCJ_MAGIC || header[1] != CCJ_VERSION
        || header[2] != CCJ_CSR || stride < CCJ_HEADER_WORDS) return;
    jacobian_record += world * stride;
  }

  int a = pair_geoms[pair_idx * 2 + 0];
  int b = pair_geoms[pair_idx * 2 + 1];
  int dim = pair_condim[pair_idx];
  float cone = float(pair_contact_offsets_dims[7]);
  float m = pair_margin_gap[pair_idx * 2 + 0];
  int slot_rows_base = offsets_base + npairs + 1;

  int ba = geom_bodyid[a];
  int bb = geom_bodyid[b];
  int bo = world * nbody;
  int jo = world * njnt;
  float diag_approx = body_invweight0[ba * 2] + body_invweight0[bb * 2];

  float d0 = pair_solimp[pair_idx * 5 + 0];
  float d1 = pair_solimp[pair_idx * 5 + 1];
  float width = pair_solimp[pair_idx * 5 + 2];
  float mid = pair_solimp[pair_idx * 5 + 3];
  float power = pair_solimp[pair_idx * 5 + 4];

  float r0 = pair_solref[pair_idx * 2 + 0];
  float r1 = pair_solref[pair_idx * 2 + 1];
  float K = r0 > 0.0f ? 1.0f / max(1e-15f, d1 * d1 * r0 * r0 * r1 * r1)
                      : -r0 / max(1e-15f, d1 * d1);
  float B = r1 > 0.0f ? 2.0f / max(1e-15f, d1 * r0) : -r1 / max(1e-15f, d1);
  float friction_B = B;
  if (cone > 0.5f &&
      (pair_solreffriction[pair_idx * 2] != 0.0f || pair_solreffriction[pair_idx * 2 + 1] != 0.0f)) {
    float fr0 = pair_solreffriction[pair_idx * 2];
    float fr1 = pair_solreffriction[pair_idx * 2 + 1];
    friction_B = fr1 > 0.0f ? 2.0f / max(1e-15f, d1 * fr0) : -fr1 / max(1e-15f, d1);
  }

  for (int k = 0; k < ncon; ++k) {
    int slot = offset + k;
    if (slot >= ncontacts_max) break;
    int out = world * ncontacts_max + slot;
    int contact_base = out * 37 + 12;
    float d = contact_records[contact_base + 0];
    if (!(d < m)) {
      row_data[out * 60] = 0.0f;
      row_data[out * 60 + 1] = d;
      slot_active_out[out] = 0.0f;
      frame[out * 12 + 0] = 0.0f;
      frame[out * 12 + 1] = 0.0f;
      frame[out * 12 + 2] = 0.0f;
      continue;
    }

    int jbase = out * 6 * nv;
    int rb = out * 60;
    int fb = out * 12;
    int row_start = pair_contact_offsets_dims[slot_rows_base + slot];

    float3 point = float3(contact_records[contact_base + 1],
                          contact_records[contact_base + 2],
                          contact_records[contact_base + 3]);
    float3 n = float3(contact_records[contact_base + 4],
                      contact_records[contact_base + 5],
                      contact_records[contact_base + 6]);
    float3 t1 = float3(contact_records[contact_base + 7],
                       contact_records[contact_base + 8],
                       contact_records[contact_base + 9]);
    float3 t2 = float3(contact_records[contact_base + 10],
                       contact_records[contact_base + 11],
                       contact_records[contact_base + 12]);

    if (!packed_rows) {
      for (int i = 0; i < dim * nv; ++i) jacobian[jbase + i] = 0.0f;
    } else {
      int block_rows = dim == 1 ? 1 : (cone < 0.5f ? 2 * (dim - 1) : dim);
      for (int rr = 0; rr < block_rows; ++rr)
        ccj_zero_row(jacobian_record, row_start + rr, nv);
    }

    float axis_velocity[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int side = 0; side < 2; ++side) {
      int body = side == 0 ? ba : bb;
      float sign = side == 0 ? -1.0f : 1.0f;
      while (body > 0 && body < nbody) {
        int ja = body_jntadr[body];
        int jn = body_jntnum[body];
        for (int jj = 0; jj < jn; ++jj) {
          int j = ja + jj;
          int da = jnt_dofadr[j];
          int typ = jnt_type[j];
          int nd = typ == 0 ? 6 : (typ == 1 ? 3 : 1);
          for (int q = 0; q < nd; ++q) {
            int dof = da + q;
            if (dof < 0 || dof >= nv) continue;
            float3 col = float3(0.0f);
            float3 angular = float3(0.0f);
            if (typ == 2) {
              col = float3(axes[(jo + j) * 3], axes[(jo + j) * 3 + 1], axes[(jo + j) * 3 + 2]);
            } else if (typ == 3) {
              float3 axis = float3(axes[(jo + j) * 3], axes[(jo + j) * 3 + 1], axes[(jo + j) * 3 + 2]);
              angular = axis;
              col = cross(axis, point - float3(anchors[(jo + j) * 3], anchors[(jo + j) * 3 + 1], anchors[(jo + j) * 3 + 2]));
            } else if (typ == 0 || typ == 1) {
              if (typ == 0 && q < 3) {
                col = float3(q == 0, q == 1, q == 2);
              } else {
                int qrot = typ == 0 ? q - 3 : q;
                float4 bq = float4(body_quat[(bo + body) * 4], body_quat[(bo + body) * 4 + 1],
                                   body_quat[(bo + body) * 4 + 2], body_quat[(bo + body) * 4 + 3]);
                float3 axis = rotate_q(bq, float3(qrot == 0, qrot == 1, qrot == 2));
                angular = axis;
                float3 pivot = typ == 0
                    ? float3(body_pos[(bo + body) * 3], body_pos[(bo + body) * 3 + 1], body_pos[(bo + body) * 3 + 2])
                    : float3(anchors[(jo + j) * 3], anchors[(jo + j) * 3 + 1], anchors[(jo + j) * 3 + 2]);
                col = cross(axis, point - pivot);
              }
            }
            float axis_j[6] = {
                sign * dot(n, col), sign * dot(t1, col), sign * dot(t2, col),
                sign * dot(n, angular), sign * dot(t1, angular), sign * dot(t2, angular)};
            float qv = qvel[world * nv + dof];
            for (int axis = 0; axis < dim; ++axis) {
              axis_velocity[axis] += axis_j[axis] * qv;
              if (!packed_rows) {
                jacobian[jbase + axis * nv + dof] += axis_j[axis];
              } else if (dim == 1) {
                ccj_add(jacobian_record, row_start, dof, axis_j[0], nv);
              } else if (cone > 0.5f) {
                ccj_add(jacobian_record, row_start + axis, dof, axis_j[axis], nv);
              }
            }
            if (packed_rows && dim > 1 && cone < 0.5f) {
              for (int axis = 1; axis < dim; ++axis) {
                float mu = pair_friction[pair_idx * 5 + axis - 1];
                ccj_add(jacobian_record, row_start + 2 * (axis - 1), dof,
                        axis_j[0] + mu * axis_j[axis], nv);
                ccj_add(jacobian_record, row_start + 2 * (axis - 1) + 1, dof,
                        axis_j[0] - mu * axis_j[axis], nv);
              }
            }
          }
        }
        body = body_parentid[body];
      }
    }

    float impedance;
    float x = width > 1e-15f ? abs((d - m) / width) : 1.0f;
    if (d0 == d1 || width <= 1e-15f) impedance = 0.5f * (d0 + d1);
    else if (x <= 0.0f) impedance = d0;
    else if (x >= 1.0f) impedance = d1;
    else {
      float y = power == 1.0f ? x : (x <= mid
          ? pow(x, power) / pow(mid, power - 1.0f)
          : 1.0f - pow(1.0f - x, power) / pow(1.0f - mid, power - 1.0f));
      impedance = d0 + y * (d1 - d0);
    }

    int max_row_eval = (dim == 3 && cone < 0.5f) ? 5 : dim;
    for (int row = 0; row < max_row_eval; ++row) {
      float vel = 0.0f;
      if (dim == 3 && cone < 0.5f && row > 0 && row < 5) {
        int axis = (row - 1) / 2 + 1;
        float sign = ((row - 1) & 1) == 0 ? 1.0f : -1.0f;
        float mu = pair_friction[pair_idx * 5 + axis - 1];
        vel = axis_velocity[0] + sign * mu * axis_velocity[axis];
      } else {
        vel = axis_velocity[row];
      }
      int r = rb + row * 7;
      row_data[r + 0] = 1.0f;
      row_data[r + 1] = d;
      row_data[r + 2] = vel;
      row_data[r + 3] = (row == 0 || (dim == 3 && cone < 0.5f))
          ? -B * vel - K * impedance * (d - m)
          : -((cone > 0.5f) ? friction_B : B) * vel;
      row_data[r + 4] = impedance;
      row_data[r + 5] = diag_approx;
      row_data[r + 6] = 0.0f;
    }
    row_data[rb + 42] = 0.0f;
    slot_active_out[out] = 1.0f;

    frame[fb + 0] = n.x; frame[fb + 1] = n.y; frame[fb + 2] = n.z;
    frame[fb + 3] = t1.x; frame[fb + 4] = t1.y; frame[fb + 5] = t1.z;
    frame[fb + 6] = t2.x; frame[fb + 7] = t2.y; frame[fb + 8] = t2.z;
    frame[fb + 9] = point.x; frame[fb + 10] = point.y; frame[fb + 11] = point.z;
  }

  for (int k = ncon; k < max_con; ++k) {
    int slot = offset + k;
    if (slot >= ncontacts_max) break;
    int out = world * ncontacts_max + slot;
    row_data[out * 60] = 0.0f;
    slot_active_out[out] = 0.0f;
    frame[out * 12 + 0] = 0.0f;
    frame[out * 12 + 1] = 0.0f;
    frame[out * 12 + 2] = 0.0f;
  }
}

inline int fast_tri(int i, int j) {
  int hi = max(i, j), lo = min(i, j);
  return (hi * (hi + 1)) / 2 + lo;
}

inline void fast_tri_row_col(int idx, thread int& ii, thread int& jj) {
  ii = int((sqrt(float(8 * idx + 1)) - 1.0f) * 0.5f);
  if ((ii + 1) * (ii + 2) <= 2 * idx) ++ii;
  if (ii * (ii + 1) > 2 * idx) --ii;
  jj = idx - (ii * (ii + 1)) / 2;
}

inline float3 fast_eval_scalar_row_shifted(
    float alpha, int kind, float r0, float jv, float invR, float R_val, float loss) {
  float r1 = r0 + alpha * jv;
  if (kind == 0) {
    float jvD = jv * invR;
    float h = jv * jvD;
    return float3(alpha * (jvD * r0 + 0.5f * alpha * h), jvD * r1, h);
  }
  if (kind == 1) {
    if (r1 < 0.0f) {
      float jvD = jv * invR;
      float h = jv * jvD;
      float dc = (r0 < 0.0f) ? alpha * (jvD * r0 + 0.5f * alpha * h) : 0.5f * invR * r1 * r1;
      return float3(dc, jvD * r1, h);
    }
    return float3(r0 < 0.0f ? -0.5f * invR * r0 * r0 : 0.0f, 0.0f, 0.0f);
  }
  if (kind == 2) {
    float bound = R_val * loss;
    bool in0 = (-bound < r0 && r0 < bound);
    bool in1 = (-bound < r1 && r1 < bound);
    if (in0 && in1) {
      float jvD = jv * invR;
      float h = jv * jvD;
      return float3(alpha * (jvD * r0 + 0.5f * alpha * h), jvD * r1, h);
    }
    if (!in0 && !in1 && ((r0 <= -bound && r1 <= -bound) || (r0 >= bound && r1 >= bound))) {
      float sgn = (r1 <= -bound) ? -1.0f : 1.0f;
      return float3(sgn * loss * alpha * jv, sgn * loss * jv, 0.0f);
    }
    float c0 = in0 ? 0.5f * invR * r0 * r0
        : (r0 <= -bound ? loss * (-0.5f * bound - r0) : loss * (-0.5f * bound + r0));
    float c1 = in1 ? 0.5f * invR * r1 * r1
        : (r1 <= -bound ? loss * (-0.5f * bound - r1) : loss * (-0.5f * bound + r1));
    if (in1) {
      return float3(c1 - c0, invR * r1 * jv, invR * jv * jv);
    }
    return float3(c1 - c0, (r1 <= -bound ? -loss : loss) * jv, 0.0f);
  }
  return float3(0.0f);
}

struct FastLinePoint {
  float alpha;
  float cost;
  float slope;
  float curvature;
};

inline bool fast_in_bracket(FastLinePoint x, FastLinePoint y) {
  return (x.slope < y.slope && y.slope < 0.0f) || (x.slope > y.slope && y.slope > 0.0f);
}

// Cancellation-free shifted elliptic cone evaluation (cost(alpha) - cost(0), slope, curv).
inline float3 fast_eval_elliptic_shifted_lane(
    float alpha,
    int dim,
    device const float* R_ptr,
    device const float* fric_ptr,
    device const float* res_ptr,
    device const float* jv_ptr) {
  float R0 = max(R_ptr[0], 1e-15f);
  float D0 = 1.0f / R0;
  float mu = max(fric_ptr[0] * sqrt(max(R_ptr[1], 0.0f) / R0), 0.0f);
  float n0 = res_ptr[0];
  float jv0 = jv_ptr[0];
  float n1 = n0 + alpha * jv0;

  if (!(mu > 1e-12f)) {
    if (n1 < 0.0f) {
      float jvD = jv0 * D0;
      float hess = jv0 * jvD;
      float dcost = (n0 < 0.0f)
          ? alpha * (jvD * n0 + 0.5f * alpha * hess)
          : 0.5f * D0 * n1 * n1;
      return float3(dcost, jvD * n1, hess);
    }
    return float3(n0 < 0.0f ? -0.5f * D0 * n0 * n0 : 0.0f, 0.0f, 0.0f);
  }

  float uu = 0.0f, uw = 0.0f, ww = 0.0f;
  float D[6];
  D[0] = D0;
  for (int j = 1; j < dim; ++j) {
    D[j] = 1.0f / max(R_ptr[j], 1e-15f);
    float f = max(fric_ptr[j - 1], 0.0f);
    float u = f * res_ptr[j];
    float w = f * jv_ptr[j];
    uu += u * u;
    uw += u * w;
    ww += w * w;
  }

  float t0 = sqrt(max(uu, 0.0f));
  int state0 = 0;  // 0: SATISFIED, 1: QUADRATIC, 2: CONE
  if (t0 <= 0.0f) {
    state0 = (n0 < 0.0f) ? 1 : 0;
  } else if (n0 >= t0) {
    state0 = 0;
  } else if (mu * mu * n0 + t0 <= 0.0f) {
    state0 = 1;
  } else {
    state0 = 2;
  }

  float tsqr_delta = alpha * (2.0f * uw + alpha * ww);
  float tsqr = max(uu + tsqr_delta, 0.0f);
  float t1 = sqrt(tsqr);
  int state1 = 0;
  if (t1 <= 0.0f) {
    state1 = (n1 < 0.0f) ? 1 : 0;
  } else if (n1 >= t1) {
    state1 = 0;
  } else if (mu * mu * n1 + t1 <= 0.0f) {
    state1 = 1;
  } else {
    state1 = 2;
  }

  float scale = D0 / (1.0f + mu * mu);
  float gap0 = n0 - t0;

  if (state1 == 0) {
    if (state0 == 0) return float3(0.0f);
    if (state0 == 2) return float3(-0.5f * scale * gap0 * gap0, 0.0f, 0.0f);
    float c0 = 0.0f;
    for (int j = 0; j < dim; ++j) c0 += 0.5f * D[j] * res_ptr[j] * res_ptr[j];
    return float3(-c0, 0.0f, 0.0f);
  }

  if (state1 == 1) {
    float slope = 0.0f, curv = 0.0f, qshift = 0.0f, c1 = 0.0f;
    for (int j = 0; j < dim; ++j) {
      float rj0 = res_ptr[j], jvj = jv_ptr[j];
      float rj1 = rj0 + alpha * jvj;
      float jvD = jvj * D[j];
      float hj = jvj * jvD;
      slope += D[j] * rj1 * jvj;
      curv += hj;
      qshift += alpha * (jvD * rj0 + 0.5f * alpha * hj);
      c1 += 0.5f * D[j] * rj1 * rj1;
    }
    if (state0 == 1) return float3(qshift, slope, curv);
    if (state0 == 0) return float3(c1, slope, curv);
    return float3(c1 - 0.5f * scale * gap0 * gap0, slope, curv);
  }

  // state1 == 2 (CONE)
  float t_inv = 1.0f / max(t1, 1e-30f);
  float T1 = (uw + alpha * ww) * t_inv;
  float T2 = (ww - T1 * T1) * t_inv;
  float gap1 = n1 - t1;
  float g1 = jv0 - T1;
  float slope = scale * gap1 * g1;
  float curv = scale * (g1 * g1 - gap1 * T2);
  if (state0 == 2) {
    float t_delta = tsqr_delta / max(t1 + t0, 1e-30f);
    float gap_delta = alpha * jv0 - t_delta;
    float dcost = 0.5f * scale * gap_delta * (2.0f * gap0 + gap_delta);
    return float3(dcost, slope, curv);
  }
  float c1 = 0.5f * scale * gap1 * gap1;
  if (state0 == 0) return float3(c1, slope, curv);
  float c0 = 0.0f;
  for (int j = 0; j < dim; ++j) c0 += 0.5f * D[j] * res_ptr[j] * res_ptr[j];
  return float3(c1 - c0, slope, curv);
}

// SIMD32 parallel shifted line-search evaluator (zero shared-memory barriers!).
inline FastLinePoint fast_primal_line_eval_simd(
    uint lane,
    float alpha,
    float lin_gauss,
    float quad_gauss,
    int n_active,
    int isl,
    device const int* a_island,
    device const int* a_kind,
    device const float* R_comp,
    device const float* invR_comp,
    device const float* hi_comp,
    device const float* res_comp,
    device const float* jv_comp,
    int n_elliptic,
    device const int* ell_island,
    device const int* ell_start_a,
    device const int* ell_dim,
    device const float* ell_fric) {
  float l_cost = 0.0f, l_slope = 0.0f, l_curv = 0.0f;

  for (int a = int(lane); a < n_active; a += 32) {
    if (a_island[a] != isl) continue;
    int kind = a_kind[a];
    if (kind == 3) continue;
    float r0 = res_comp[a];
    float jv = jv_comp[a];
    float r1 = r0 + alpha * jv;
    float invR = invR_comp[a];
    if (kind == 0) {
      float jvD = jv * invR;
      float h = jv * jvD;
      l_cost += alpha * (jvD * r0 + 0.5f * alpha * h);
      l_slope += jvD * r1;
      l_curv += h;
    } else if (kind == 1) {
      if (r1 < 0.0f) {
        float jvD = jv * invR;
        float h = jv * jvD;
        l_cost += (r0 < 0.0f) ? alpha * (jvD * r0 + 0.5f * alpha * h)
                              : 0.5f * invR * r1 * r1;
        l_slope += jvD * r1;
        l_curv += h;
      } else if (r0 < 0.0f) {
        l_cost -= 0.5f * invR * r0 * r0;
      }
    } else if (kind == 2) {
      float loss = hi_comp[a];
      float bound = R_comp[a] * loss;
      bool in0 = (-bound < r0 && r0 < bound);
      bool in1 = (-bound < r1 && r1 < bound);
      if (in0 && in1) {
        float jvD = jv * invR;
        float h = jv * jvD;
        l_cost += alpha * (jvD * r0 + 0.5f * alpha * h);
        l_slope += jvD * r1;
        l_curv += h;
      } else if (!in0 && !in1 && ((r0 <= -bound && r1 <= -bound) || (r0 >= bound && r1 >= bound))) {
        float sgn = (r1 <= -bound) ? -1.0f : 1.0f;
        l_cost += sgn * loss * alpha * jv;
        l_slope += sgn * loss * jv;
      } else {
        float c0 = in0 ? 0.5f * invR * r0 * r0
            : (r0 <= -bound ? loss * (-0.5f * bound - r0) : loss * (-0.5f * bound + r0));
        float c1 = in1 ? 0.5f * invR * r1 * r1
            : (r1 <= -bound ? loss * (-0.5f * bound - r1) : loss * (-0.5f * bound + r1));
        l_cost += c1 - c0;
        if (in1) {
          l_slope += invR * r1 * jv;
          l_curv += invR * jv * jv;
        } else {
          l_slope += (r1 <= -bound ? -loss : loss) * jv;
        }
      }
    }
  }

  for (int eb = int(lane); eb < n_elliptic; eb += 32) {
    if (ell_island[eb] != isl) continue;
    int s = ell_start_a[eb];
    int dim = ell_dim[eb];
    float3 pt = fast_eval_elliptic_shifted_lane(
        alpha, dim, R_comp + s, ell_fric + eb * 5, res_comp + s, jv_comp + s);
    l_cost += pt.x;
    l_slope += pt.y;
    l_curv += pt.z;
  }

  float tot_cost = alpha * (lin_gauss + alpha * quad_gauss) + simd_sum(l_cost);
  float tot_slope = lin_gauss + 2.0f * alpha * quad_gauss + simd_sum(l_slope);
  float tot_curv = 2.0f * quad_gauss + simd_sum(l_curv);
  return {alpha, tot_cost, tot_slope, max(tot_curv, 1e-20f)};
}

// Fused 3-alpha shifted line-search evaluator (1 coalesced DRAM pass instead of 3!).
inline void fast_primal_line_eval_3alphas_simd(
    uint lane,
    float a0,
    float a1,
    float a2,
    float lin_gauss,
    float quad_gauss,
    int n_active,
    int isl,
    device const int* a_island,
    device const int* a_kind,
    device const float* R_comp,
    device const float* invR_comp,
    device const float* hi_comp,
    device const float* res_comp,
    device const float* jv_comp,
    int n_elliptic,
    device const int* ell_island,
    device const int* ell_start_a,
    device const int* ell_dim,
    device const float* ell_fric,
    thread FastLinePoint& p0_out,
    thread FastLinePoint& p1_out,
    thread FastLinePoint& p2_out) {
  float3 acc0 = float3(0.0f), acc1 = float3(0.0f), acc2 = float3(0.0f);

  for (int a = int(lane); a < n_active; a += 32) {
    if (a_island[a] != isl) continue;
    int kind = a_kind[a];
    if (kind == 3) continue;
    float r0 = res_comp[a];
    float jv = jv_comp[a];
    float invR = invR_comp[a];
    float R_val = (kind == 2) ? R_comp[a] : 0.0f;
    float loss = (kind == 2) ? hi_comp[a] : 0.0f;
    acc0 += fast_eval_scalar_row_shifted(a0, kind, r0, jv, invR, R_val, loss);
    acc1 += fast_eval_scalar_row_shifted(a1, kind, r0, jv, invR, R_val, loss);
    acc2 += fast_eval_scalar_row_shifted(a2, kind, r0, jv, invR, R_val, loss);
  }

  for (int eb = int(lane); eb < n_elliptic; eb += 32) {
    if (ell_island[eb] != isl) continue;
    int s = ell_start_a[eb];
    int dim = ell_dim[eb];
    acc0 += fast_eval_elliptic_shifted_lane(a0, dim, R_comp + s, ell_fric + eb * 5, res_comp + s, jv_comp + s);
    acc1 += fast_eval_elliptic_shifted_lane(a1, dim, R_comp + s, ell_fric + eb * 5, res_comp + s, jv_comp + s);
    acc2 += fast_eval_elliptic_shifted_lane(a2, dim, R_comp + s, ell_fric + eb * 5, res_comp + s, jv_comp + s);
  }

  float3 s0 = simd_sum(acc0);
  float3 s1 = simd_sum(acc1);
  float3 s2 = simd_sum(acc2);
  p0_out = {a0, a0 * (lin_gauss + a0 * quad_gauss) + s0.x, lin_gauss + 2.0f * a0 * quad_gauss + s0.y, max(2.0f * quad_gauss + s0.z, 1e-20f)};
  p1_out = {a1, a1 * (lin_gauss + a1 * quad_gauss) + s1.x, lin_gauss + 2.0f * a1 * quad_gauss + s1.y, max(2.0f * quad_gauss + s1.z, 1e-20f)};
  p2_out = {a2, a2 * (lin_gauss + a2 * quad_gauss) + s2.x, lin_gauss + 2.0f * a2 * quad_gauss + s2.y, max(2.0f * quad_gauss + s2.z, 1e-20f)};
}

// Parallel SIMD32 island state evaluation in threadgroup SRAM (nv <= 64).
inline float fast_eval_island_state_tg(
    uint lane,
    threadgroup const float* q_vec,
    device const float* q0_world,
    threadgroup const float* tg_M,
    int v,
    int nv_isl,
    threadgroup const int* tg_isl_dofs,
    int isl,
    int n_active,
    device const int* a_island,
    device const int* a_kind,
    device const float* J_comp,
    device const float* R_comp,
    device const float* invR_comp,
    device const float* aref_comp,
    device const float* hi_comp,
    int n_elliptic,
    device const int* ell_island,
    device const int* ell_start_a,
    device const int* ell_dim,
    device const float* ell_fric,
    device float* res_comp,
    device float* force_comp,
    device float* hess_comp,
    threadgroup float* tg_ma_diff,
    threadgroup float* tg_grad,
    bool write_forces) {
  float l_cost = 0.0f;
  for (int ii = int(lane); ii < nv_isl; ii += 32) {
    int di = tg_isl_dofs[ii];
    float mdiff = 0.0f;
    for (int jj = 0; jj < nv_isl; ++jj) {
      int dj = tg_isl_dofs[jj];
      mdiff += tg_M[fast_tri(di, dj)] * (q_vec[dj] - q0_world[dj]);
    }
    tg_ma_diff[ii] = mdiff;
    if (write_forces) tg_grad[ii] = mdiff;
    l_cost += 0.5f * (q_vec[di] - q0_world[di]) * mdiff;
  }

  for (int a = int(lane); a < n_active; a += 32) {
    if (a_island[a] != isl) continue;
    float r_val = -aref_comp[a];
    for (int ii = 0; ii < nv_isl; ++ii) {
      int di = tg_isl_dofs[ii];
      r_val += J_comp[a * v + di] * q_vec[di];
    }
    res_comp[a] = r_val;
    int kind = a_kind[a];
    if (kind == 3) continue;
    float invR = invR_comp[a];
    float f_a = 0.0f, h_a = 0.0f;
    if (kind == 0) {
      l_cost += 0.5f * invR * r_val * r_val;
      f_a = -invR * r_val;
      h_a = invR;
    } else if (kind == 1) {
      if (r_val < 0.0f) {
        l_cost += 0.5f * invR * r_val * r_val;
        f_a = -invR * r_val;
        h_a = invR;
      }
    } else if (kind == 2) {
      float loss = hi_comp[a];
      float bound = R_comp[a] * loss;
      if (-bound < r_val && r_val < bound) {
        l_cost += 0.5f * invR * r_val * r_val;
        f_a = -invR * r_val;
        h_a = invR;
      } else if (r_val <= -bound) {
        l_cost += loss * (-0.5f * bound - r_val);
        f_a = loss;
      } else {
        l_cost += loss * (-0.5f * bound + r_val);
        f_a = -loss;
      }
    }
    if (write_forces) {
      force_comp[a] = f_a;
      hess_comp[a] = h_a;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  for (int eb = int(lane); eb < n_elliptic; eb += 32) {
    if (ell_island[eb] != isl) continue;
    int s = ell_start_a[eb];
    int dim = ell_dim[eb];
    thread float lr[6], lf[6], lh[36];
    for (int k = 0; k < dim; ++k) lr[k] = res_comp[s + k];
    l_cost += fast_elliptic_cost_force_hessian(lr, R_comp + s, ell_fric + eb * 5, dim, lf, lh);
    if (write_forces) {
      for (int k = 0; k < dim; ++k) {
        force_comp[s + k] = lf[k];
        hess_comp[s + k] = 0.0f;
      }
    }
  }

  float total_cost = simd_sum(l_cost);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (write_forces) {
    for (int a_base = 0; a_base < n_active; a_base += 32) {
      int a_lane = a_base + int(lane);
      float f_lane = (a_lane < n_active && a_island[a_lane] == isl) ? force_comp[a_lane] : 0.0f;
      uint mask = simd_or(f_lane != 0.0f ? (1u << lane) : 0u);
      while (mask != 0u) {
        int bit = ctz(mask);
        mask &= (mask - 1u);
        int a = a_base + bit;
        float f_a = simd_broadcast(f_lane, ushort(bit));
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          tg_grad[ii] -= J_comp[a * v + tg_isl_dofs[ii]] * f_a;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return total_cost;
}

// Parallel SIMD32 Hessian assembly + Cholesky + solve in threadgroup SRAM.
inline bool fast_factor_and_solve_island_tg(
    uint lane,
    bool include_constraint_hessian,
    threadgroup const float* tg_M,
    int v,
    int nv_isl,
    threadgroup const int* tg_isl_dofs,
    int isl,
    int n_active,
    device const int* a_island,
    device const int* a_kind,
    device const float* J_comp,
    device const float* R_comp,
    device const float* res_comp,
    device const float* hess_comp,
    int n_elliptic,
    device const int* ell_island,
    device const int* ell_start_a,
    device const int* ell_dim,
    device const float* ell_fric,
    threadgroup const float* tg_grad,
    threadgroup float* tg_H,
    threadgroup float* tg_work_y,
    threadgroup float* tg_mgrad,
    threadgroup float* tg_j,
    threadgroup float* tg_lh,
    threadgroup int& tg_fail) {
  int ntri_isl = (nv_isl * (nv_isl + 1)) / 2;
  for (int idx = int(lane); idx < ntri_isl; idx += 32) {
    int ii, jj;
    fast_tri_row_col(idx, ii, jj);
    tg_H[idx] = tg_M[fast_tri(tg_isl_dofs[ii], tg_isl_dofs[jj])];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (include_constraint_hessian) {
    for (int a_base = 0; a_base < n_active; a_base += 32) {
      int a_lane = a_base + int(lane);
      float h_lane = (a_lane < n_active && a_island[a_lane] == isl && a_kind[a_lane] != 3)
          ? hess_comp[a_lane] : 0.0f;
      uint mask = simd_or(h_lane > 0.0f ? (1u << lane) : 0u);
      while (mask != 0u) {
        int bit = ctz(mask);
        mask &= (mask - 1u);
        int a = a_base + bit;
        float scale_h = sqrt(simd_broadcast(h_lane, ushort(bit)));
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          tg_j[ii] = scale_h * J_comp[a * v + tg_isl_dofs[ii]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(lane); idx < ntri_isl; idx += 32) {
          int ii, jj;
          fast_tri_row_col(idx, ii, jj);
          tg_H[idx] += tg_j[ii] * tg_j[jj];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (include_constraint_hessian && n_elliptic > 0) {
    for (int eb = 0; eb < n_elliptic; ++eb) {
      if (ell_island[eb] != isl) continue;
      int s = ell_start_a[eb];
      int dim = ell_dim[eb];
      if (lane == 0) {
        thread float lr[6], lf[6], lh[36];
        for (int k = 0; k < dim; ++k) lr[k] = res_comp[s + k];
        fast_elliptic_cost_force_hessian(lr, R_comp + s, ell_fric + eb * 5, dim, lf, lh);
        for (int k = 0; k < 36; ++k) tg_lh[k] = lh[k];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = int(lane); idx < ntri_isl; idx += 32) {
        int ii, jj;
        fast_tri_row_col(idx, ii, jj);
        int di = tg_isl_dofs[ii];
        int dj = tg_isl_dofs[jj];
        float add_v = 0.0f;
        for (int a_row = 0; a_row < dim; ++a_row) {
          float ja = J_comp[(s + a_row) * v + di];
          if (ja == 0.0f) continue;
          float row_sum = 0.0f;
          for (int b_col = 0; b_col < dim; ++b_col) {
            row_sum += tg_lh[a_row * 6 + b_col] * J_comp[(s + b_col) * v + dj];
          }
          add_v += ja * row_sum;
        }
        tg_H[idx] += add_v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane == 0) tg_fail = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < nv_isl; ++k) {
    int kk_idx = (k * (k + 1)) / 2 + k;
    if (lane == 0) {
      float d = tg_H[kk_idx];
      if (!(d > 1e-12f) || !isfinite(d)) tg_fail = 1;
      else tg_H[kk_idx] = sqrt(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_fail != 0) return false;
    float inv_piv = 1.0f / tg_H[kk_idx];
    for (int ii = k + 1 + int(lane); ii < nv_isl; ii += 32) {
      tg_H[(ii * (ii + 1)) / 2 + k] *= inv_piv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int rem = nv_isl - (k + 1);
    int rtri = (rem * (rem + 1)) / 2;
    for (int idx = int(lane); idx < rtri; idx += 32) {
      int ri, rj;
      fast_tri_row_col(idx, ri, rj);
      int ii = (k + 1) + ri;
      int jj = (k + 1) + rj;
      tg_H[(ii * (ii + 1)) / 2 + jj] -= tg_H[(ii * (ii + 1)) / 2 + k] * tg_H[(jj * (jj + 1)) / 2 + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0) {
    for (int ii = 0; ii < nv_isl; ++ii) {
      int row_off = (ii * (ii + 1)) / 2;
      float sum = tg_grad[ii];
      for (int kk = 0; kk < ii; ++kk) sum -= tg_H[row_off + kk] * tg_work_y[kk];
      tg_work_y[ii] = sum / tg_H[row_off + ii];
    }
    for (int ii = nv_isl - 1; ii >= 0; --ii) {
      float sum = tg_work_y[ii];
      for (int kk = ii + 1; kk < nv_isl; ++kk) sum -= tg_H[(kk * (kk + 1)) / 2 + ii] * tg_mgrad[kk];
      tg_mgrad[ii] = sum / tg_H[(ii * (ii + 1)) / 2 + ii];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return true;
}

// Device-pointer fallback helpers for huge single worlds (nv > 64).
inline float fast_eval_island_state_dev(
    uint lane,
    device const float* q_vec,
    device const float* q0_world,
    device const float* M_dense,
    int v,
    int nv_isl,
    device const int* isl_dofs,
    int isl,
    int n_active,
    device const int* a_island,
    device const int* a_kind,
    device const float* J_comp,
    device const float* R_comp,
    device const float* invR_comp,
    device const float* aref_comp,
    device const float* hi_comp,
    int n_elliptic,
    device const int* ell_island,
    device const int* ell_start_a,
    device const int* ell_dim,
    device const float* ell_fric,
    device float* res_comp,
    device float* force_comp,
    device float* hess_comp,
    device float* ma_diff,
    device float* grad,
    bool write_forces) {
  float l_cost = 0.0f;
  for (int ii = int(lane); ii < nv_isl; ii += 32) {
    int di = isl_dofs[ii];
    float mdiff = 0.0f;
    for (int jj = 0; jj < nv_isl; ++jj) {
      int dj = isl_dofs[jj];
      mdiff += M_dense[di * v + dj] * (q_vec[dj] - q0_world[dj]);
    }
    ma_diff[ii] = mdiff;
    if (write_forces) grad[ii] = mdiff;
    l_cost += 0.5f * (q_vec[di] - q0_world[di]) * mdiff;
  }
  for (int a = int(lane); a < n_active; a += 32) {
    if (a_island[a] != isl) continue;
    float r_val = -aref_comp[a];
    for (int ii = 0; ii < nv_isl; ++ii) r_val += J_comp[a * v + isl_dofs[ii]] * q_vec[isl_dofs[ii]];
    res_comp[a] = r_val;
    int kind = a_kind[a];
    if (kind == 3) continue;
    float invR = invR_comp[a];
    float f_a = 0.0f, h_a = 0.0f;
    if (kind == 0) { l_cost += 0.5f * invR * r_val * r_val; f_a = -invR * r_val; h_a = invR; }
    else if (kind == 1) { if (r_val < 0.0f) { l_cost += 0.5f * invR * r_val * r_val; f_a = -invR * r_val; h_a = invR; } }
    else if (kind == 2) {
      float loss = hi_comp[a], bound = R_comp[a] * loss;
      if (-bound < r_val && r_val < bound) { l_cost += 0.5f * invR * r_val * r_val; f_a = -invR * r_val; h_a = invR; }
      else if (r_val <= -bound) { l_cost += loss * (-0.5f * bound - r_val); f_a = loss; }
      else { l_cost += loss * (-0.5f * bound + r_val); f_a = -loss; }
    }
    if (write_forces) { force_comp[a] = f_a; hess_comp[a] = h_a; }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (int eb = int(lane); eb < n_elliptic; eb += 32) {
    if (ell_island[eb] != isl) continue;
    int s = ell_start_a[eb], dim = ell_dim[eb];
    thread float lr[6], lf[6], lh[36];
    for (int k = 0; k < dim; ++k) lr[k] = res_comp[s + k];
    l_cost += fast_elliptic_cost_force_hessian(lr, R_comp + s, ell_fric + eb * 5, dim, lf, lh);
    if (write_forces) {
      for (int k = 0; k < dim; ++k) { force_comp[s + k] = lf[k]; hess_comp[s + k] = 0.0f; }
    }
  }
  float tot = simd_sum(l_cost);
  threadgroup_barrier(mem_flags::mem_device);
  if (write_forces) {
    for (int ii = int(lane); ii < nv_isl; ii += 32) {
      int di = isl_dofs[ii];
      float g_acc = grad[ii];
      for (int a = 0; a < n_active; ++a) {
        if (a_island[a] != isl) continue;
        float f_a = force_comp[a];
        if (f_a != 0.0f) g_acc -= J_comp[a * v + di] * f_a;
      }
      grad[ii] = g_acc;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  return tot;
}

template <int MAX_NV, int MAX_TRI>
inline void solve_coupled_constraints_fast_impl(
    device const float* mass,
    device const float* tendon_armature_blocks,
    device const float* qacc_smooth,
    device const float* qacc_warmstart,
    device const float* qpos,
    device const float* qvel,
    device const int* eq_active,
    device const float* contact_jacobian,
    device const float* contact_row_data,
    device const int* contact_count,
    device const float* workspace_J,
    device float* workspace_debug,
    device float* fast_scratch,
    device int* fast_int_scratch,
    device float* out_force,
    device float* out_acc,
    device int* out_status,
    device float* out_diagnostics,
    device float* out_contact_force,
    constant int* dims,
    device const int* fast_int_const,
    device const float* fast_float_const,
    uint world,
    uint lane,
    threadgroup float* tg_M,
    threadgroup float* tg_H,
    threadgroup float* tg_vec,
    threadgroup float* tg_j,
    threadgroup float* tg_lh,
    threadgroup int* tg_isl_dofs,
    threadgroup int* tg_meta) {
  int nq = dims[0];
  int nv = dims[1];
  int nj = dims[2];
  int neq = dims[3];
  int ncontacts_max = dims[4];
  int batch = dims[5];
  int flags = dims[6];
  bool refsafe = (dims[7] & 1) != 0;
  int maxiter = dims[8];
  int nr = dims[9];
  int cone_type = dims[10];
  int nbody = dims[11];
  int n_eq_rows = nr > 0 ? clamp(dims[14], 0, nr) : 0;
  int ten_base = nr > 0 ? clamp(dims[16], 0, nr) : 0;
  int ten_rows = nr > 0 ? clamp(dims[17], 0, nr) : 0;
  int solver_type = dims[19];
  int ntree = dims[22];
  int dof_tree_offset = dims[23];
  int row_meta_offset = dims[24];
  int disable_island_bit = dims[26];
  if (world >= uint(batch)) return;

  int fast_float_stride = fast_int_const[0];
  int fast_int_stride = fast_int_const[1];
  int debug_stride = fast_int_const[2];
  int sparse_mass = fast_int_const[3];
  int has_armature = fast_int_const[4];
  int only_joint_eq = fast_int_const[5];
  int warmstart_valid = fast_int_const[6];
  int ls_iterations = fast_int_const[7];
  int npairs = fast_int_const[8];

  device const int* joint_qadr = fast_int_const + fast_int_const[9];
  device const int* joint_dadr = fast_int_const + fast_int_const[10];
  device const int* joint_limited = fast_int_const + fast_int_const[11];
  device const int* eq_obj = fast_int_const + fast_int_const[12];
  device const int* contact_condim = fast_int_const + fast_int_const[13];
  device const int* pair_offset = fast_int_const + fast_int_const[14];
  device const int* component_layout = fast_int_const + fast_int_const[15];

  device const float* params = fast_float_const + fast_int_const[16];
  device const float* qpos0 = fast_float_const + fast_int_const[17];
  device const float* joint_limit_params = fast_float_const + fast_int_const[18];
  device const float* joint_sol_params = fast_float_const + fast_int_const[19];
  device const float* frictionloss = fast_float_const + fast_int_const[20];
  device const float* invweight = fast_float_const + fast_int_const[21];
  device const float* dof_sol_params = fast_float_const + fast_int_const[22];
  device const float* eq_data = fast_float_const + fast_int_const[23];
  device const float* eq_sol_params = fast_float_const + fast_int_const[24];
  device const float* contact_friction = fast_float_const + fast_int_const[25];
  int r_cap = fast_int_const[26];
  int e_cap_in = fast_int_const[27];

  int qb = int(world) * nv;
  int pb = int(world) * nq;
  if (lane == 0) out_status[world] = 0;
  if (lane < 10) out_diagnostics[world * 10 + int(lane)] = 0.0f;
  if (nv <= 0) return;

  for (int d = int(lane); d < nv; d += 32) {
    out_force[qb + d] = 0.0f;
    out_acc[qb + d] = qacc_smooth[qb + d];
    out_acc[batch * nv + qb + d] = 0.0f;
  }

  int v = max(nv, 1);
  int r = max(r_cap, 1);
  int nb = max(nbody, 1);
  int t_cap = max(ntree, 1);
  int e_cap = max(e_cap_in, 1);

  device int* isc = fast_int_scratch + int(world) * fast_int_stride;
  device int* dof_island = isc;
  device int* midpoint_blocked_body = dof_island + v;
  device int* midpoint_blocked_tree = midpoint_blocked_body + nb;
  device int* uf_parent = midpoint_blocked_tree + t_cap;
  device int* uf_used = uf_parent + t_cap;
  device int* uf_root_label = uf_used + t_cap;
  device int* isl_dofs_dev = uf_root_label + t_cap;
  device int* a_logical_row = isl_dofs_dev + v;
  device int* a_kind = a_logical_row + r;
  device int* a_slot = a_kind + r;
  device int* a_edge_idx = a_slot + r;
  device int* a_island = a_edge_idx + r;
  device int* ell_start_a = a_island + r;
  device int* ell_dim = ell_start_a + e_cap;
  device int* ell_island = ell_dim + e_cap;

  for (int d = int(lane); d < nv; d += 32) dof_island[d] = -1;
  for (int b_i = int(lane); b_i < nbody; b_i += 32) midpoint_blocked_body[b_i] = 0;
  for (int tr = int(lane); tr < ntree; tr += 32) midpoint_blocked_tree[tr] = 0;

  if (nr <= 0 || (flags & 1) != 0) return;

  device float* fsc = fast_scratch + int(world) * fast_float_stride;
  device float* M_dense = fsc;
  device float* H_dense = M_dense + v * v;
  device float* acc_dev = H_dense + v * v;
  device float* cand_acc_dev = acc_dev + v;
  device float* grad_dev = cand_acc_dev + v;
  device float* prev_grad_dev = grad_dev + v;
  device float* mgrad_dev = prev_grad_dev + v;
  device float* prev_mgrad_dev = mgrad_dev + v;
  device float* search_dev = prev_mgrad_dev + v;
  device float* mv_dev = search_dev + v;
  device float* ma_diff_dev = mv_dev + v;
  device float* work_y_dev = ma_diff_dev + v;
  device float* J_comp = work_y_dev + v;
  device float* R_comp = J_comp + r * v;
  device float* invR_comp = R_comp + r;
  device float* aref_comp = invR_comp + r;
  device float* lo_comp = aref_comp + r;
  device float* hi_comp = lo_comp + r;
  device float* res_comp = hi_comp + r;
  device float* force_comp = res_comp + r;
  device float* hess_comp = force_comp + r;
  device float* jv_comp = hess_comp + r;
  device float* ell_fric = jv_comp + r;

  device float* dbg = workspace_debug + int(world) * debug_stride;
  device const float* J_world = ccj_world(workspace_J, int(world), nr, nv, dims);
  device const int* jheader = ccj_header(J_world);
  bool j_csr = (jheader[2] == CCJ_CSR);
  device const int* j_rowptr = j_csr ? (reinterpret_cast<device const int*>(J_world) + jheader[6]) : nullptr;
  device const int* j_cols = j_csr ? (reinterpret_cast<device const int*>(J_world) + jheader[7]) : nullptr;
  int j_val_off = jheader[8];

  float timestep = params[0];
  float impratio = params[1];
  float mean_inertia = params[4];
  float ls_tolerance = params[5];
  float tol = params[6];
  int base_contact = n_eq_rows + nv + 2 * nj + ten_rows;

  int n_active = 0;
  int n_elliptic = 0;

  // 1a..1d: Non-contact active rows (assembled by lane 0, then synced; tiny count <= ~60).
  if (lane == 0) {
    if ((flags & 2) == 0 && n_eq_rows > 0) {
      if (only_joint_eq != 0) {
        for (int e = 0; e < neq; ++e) {
          if (eq_active[int(world) * neq + e] == 0) continue;
          int j1 = eq_obj[e * 2], j2 = eq_obj[e * 2 + 1];
          if (j1 < 0 || j1 >= nj) continue;
          int row = e;
          if (row >= nr || n_active >= r) break;
          int q1 = joint_qadr[j1], d1 = joint_dadr[j1];
          float pos = qpos[pb + q1] - qpos0[q1] - eq_data[e * 11];
          float vel = qvel[qb + d1];
          float diag = invweight[d1];
          float deriv = 0.0f;
          int d2 = -1;
          if (j2 >= 0 && j2 < nj) {
            int q2 = joint_qadr[j2];
            d2 = joint_dadr[j2];
            float dif = qpos[pb + q2] - qpos0[q2];
            float poly = 0.0f, pwr = dif;
            for (int k = 0; k < 4; ++k) {
              float coeff = eq_data[e * 11 + k + 1];
              poly += coeff * pwr;
              deriv += float(k + 1) * coeff * pow(dif, float(k));
              pwr *= dif;
            }
            pos -= poly;
            vel -= deriv * qvel[qb + d2];
            diag += invweight[d2];
          }
          float imp = eq_impedance(eq_sol_params, e, pos, 0.0f);
          float d_width = max(1e-15f, eq_sol_params[e * 14 + 3]);
          float r0 = eq_sol_params[e * 14 + 0], r1 = eq_sol_params[e * 14 + 1];
          if (refsafe && r0 > 0.0f) r0 = max(r0, 2.0f * timestep);
          float K = r0 > 0.0f ? 1.0f / max(1e-15f, d_width * d_width * r0 * r0 * r1 * r1)
                              : -r0 / max(1e-15f, d_width * d_width);
          float B = r1 > 0.0f ? 2.0f / max(1e-15f, d_width * r0) : -r1 / d_width;
          float R_val = max(1e-15f, (1.0f - imp) * diag / max(imp, 1e-15f));
          float ar_val = -B * vel - K * imp * pos;
          if (!(R_val > 0.0f || abs(ar_val) > 0.0f)) continue;
          int a = n_active++;
          for (int d = 0; d < nv; ++d) J_comp[a * v + d] = 0.0f;
          J_comp[a * v + d1] = 1.0f;
          if (d2 >= 0) J_comp[a * v + d2] -= deriv;
          R_comp[a] = R_val;
          invR_comp[a] = 1.0f / max(R_val, 1e-15f);
          aref_comp[a] = ar_val;
          lo_comp[a] = -INFINITY;
          hi_comp[a] = INFINITY;
          a_logical_row[a] = row;
          a_kind[a] = 0;
          a_slot[a] = -1;
          a_edge_idx[a] = 0;
        }
      } else {
        for (int row = 0; row < n_eq_rows && n_active < r; ++row) {
          float meta_v = dbg[6 * nr + row];
          float R_val = dbg[row];
          float ar_val = dbg[nr + row];
          if (!((meta_v > 0.5f) || (R_val > 0.0f || abs(ar_val) > 0.0f))) continue;
          int a = n_active++;
          for (int d = 0; d < nv; ++d) J_comp[a * v + d] = 0.0f;
          if (j_csr) {
            for (int s = j_rowptr[row]; s < j_rowptr[row + 1]; ++s)
              J_comp[a * v + j_cols[s]] = J_world[j_val_off + s];
          } else {
            for (int d = 0; d < nv; ++d)
              J_comp[a * v + d] = J_world[j_val_off + row * nv + d];
          }
          R_comp[a] = max(R_val, 1e-15f);
          invR_comp[a] = 1.0f / max(R_val, 1e-15f);
          aref_comp[a] = ar_val;
          lo_comp[a] = -INFINITY;
          hi_comp[a] = INFINITY;
          a_logical_row[a] = row;
          a_kind[a] = 0;
          a_slot[a] = -1;
          a_edge_idx[a] = 0;
        }
      }
    }

    if ((flags & 4) == 0) {
      for (int d = 0; d < nv && n_active < r; ++d) {
        float loss = frictionloss[d];
        if (loss <= 0.0f) continue;
        float comp = 0.0f, aref = 0.0f;
        fast_reference_params(dof_sol_params + d * 7, dof_sol_params + d * 7 + 2,
                              0.0f, 0.0f, qvel[qb + d], invweight[d], true,
                              timestep, refsafe, comp, aref);
        int a = n_active++;
        for (int k = 0; k < nv; ++k) J_comp[a * v + k] = 0.0f;
        J_comp[a * v + d] = 1.0f;
        R_comp[a] = comp;
        invR_comp[a] = 1.0f / max(comp, 1e-15f);
        aref_comp[a] = aref;
        lo_comp[a] = -loss;
        hi_comp[a] = loss;
        a_logical_row[a] = n_eq_rows + d;
        a_kind[a] = 2;
        a_slot[a] = -1;
        a_edge_idx[a] = 0;
      }
    }

    if ((flags & 8) == 0) {
      for (int j = 0; j < nj && n_active < r; ++j) {
        int limpack = joint_limited[j];
        if ((limpack & 1) == 0) continue;
        int d = joint_dadr[j], q = joint_qadr[j];
        float margin = joint_limit_params[j * 3 + 2];
        if (((limpack >> 1) & 3) == 1) {
          float4 quat = float4(qpos[pb + q], qpos[pb + q + 1], qpos[pb + q + 2], qpos[pb + q + 3]);
          float nq4 = length(quat);
          quat = nq4 > 1e-30f ? quat / nq4 : float4(1, 0, 0, 0);
          float3 vv = quat.yzw;
          float s = length(vv);
          float speed = 2.0f * atan2(s, quat.x);
          if (speed > 3.14159265358979f) speed -= 2.0f * 3.14159265358979f;
          float3 aa = s > 1e-30f ? vv * (speed / s) : float3(0.0f);
          float value = length(aa);
          float3 naxis = value > 1e-30f ? aa / value : float3(0.0f);
          float rmax = max(joint_limit_params[j * 3], joint_limit_params[j * 3 + 1]);
          float dist = rmax - value;
          if (dist < margin && n_active < r) {
            int a = n_active++;
            for (int k = 0; k < nv; ++k) J_comp[a * v + k] = 0.0f;
            float vel = 0.0f;
            for (int k = 0; k < 3; ++k) {
              int dof = d + k;
              if (dof >= 0 && dof < nv) {
                J_comp[a * v + dof] = -naxis[k];
                vel += -naxis[k] * qvel[qb + dof];
              }
            }
            float comp = 0.0f, aref = 0.0f;
            fast_reference_params(joint_sol_params + j * 7, joint_sol_params + j * 7 + 2,
                                  dist, margin, vel, invweight[d], false,
                                  timestep, refsafe, comp, aref);
            R_comp[a] = comp;
            invR_comp[a] = 1.0f / max(comp, 1e-15f);
            aref_comp[a] = aref;
            lo_comp[a] = 0.0f;
            hi_comp[a] = INFINITY;
            a_logical_row[a] = n_eq_rows + nv + 2 * j;
            a_kind[a] = 1;
            a_slot[a] = -1;
            a_edge_idx[a] = 0;
          }
        } else {
          float dist0 = qpos[pb + q] - joint_limit_params[j * 3 + 0];
          if (dist0 < margin && n_active < r) {
            float comp = 0.0f, aref = 0.0f;
            fast_reference_params(joint_sol_params + j * 7, joint_sol_params + j * 7 + 2,
                                  dist0, margin, qvel[qb + d], invweight[d], false,
                                  timestep, refsafe, comp, aref);
            int a = n_active++;
            for (int k = 0; k < nv; ++k) J_comp[a * v + k] = 0.0f;
            J_comp[a * v + d] = 1.0f;
            R_comp[a] = comp;
            invR_comp[a] = 1.0f / max(comp, 1e-15f);
            aref_comp[a] = aref;
            lo_comp[a] = 0.0f;
            hi_comp[a] = INFINITY;
            a_logical_row[a] = n_eq_rows + nv + 2 * j;
            a_kind[a] = 1;
            a_slot[a] = -1;
            a_edge_idx[a] = 0;
          }
          float dist1 = joint_limit_params[j * 3 + 1] - qpos[pb + q];
          if (dist1 < margin && n_active < r) {
            float comp = 0.0f, aref = 0.0f;
            fast_reference_params(joint_sol_params + j * 7, joint_sol_params + j * 7 + 2,
                                  dist1, margin, -qvel[qb + d], invweight[d], false,
                                  timestep, refsafe, comp, aref);
            int a = n_active++;
            for (int k = 0; k < nv; ++k) J_comp[a * v + k] = 0.0f;
            J_comp[a * v + d] = -1.0f;
            R_comp[a] = comp;
            invR_comp[a] = 1.0f / max(comp, 1e-15f);
            aref_comp[a] = aref;
            lo_comp[a] = 0.0f;
            hi_comp[a] = INFINITY;
            a_logical_row[a] = n_eq_rows + nv + 2 * j + 1;
            a_kind[a] = 1;
            a_slot[a] = -1;
            a_edge_idx[a] = 0;
          }
        }
      }
    }

    if (ten_rows > 0) {
      int ten_stop = min(nr, ten_base + ten_rows);
      for (int row = ten_base; row < ten_stop && n_active < r; ++row) {
        if (dbg[6 * nr + row] <= 0.5f) continue;
        float R_val = max(dbg[row], 1e-15f);
        float lo_v = dbg[4 * nr + row], hi_v = dbg[5 * nr + row];
        bool is_fric = (lo_v < 0.0f && hi_v > 0.0f && isfinite(lo_v) && isfinite(hi_v));
        int a = n_active++;
        for (int d = 0; d < nv; ++d) J_comp[a * v + d] = 0.0f;
        if (j_csr) {
          for (int s = j_rowptr[row]; s < j_rowptr[row + 1]; ++s)
            J_comp[a * v + j_cols[s]] = J_world[j_val_off + s];
        } else {
          for (int d = 0; d < nv; ++d)
            J_comp[a * v + d] = J_world[j_val_off + row * nv + d];
        }
        R_comp[a] = R_val;
        invR_comp[a] = 1.0f / R_val;
        aref_comp[a] = dbg[nr + row];
        lo_comp[a] = lo_v;
        hi_comp[a] = hi_v;
        a_logical_row[a] = row;
        a_kind[a] = is_fric ? 2 : 1;
        a_slot[a] = -1;
        a_edge_idx[a] = 0;
      }
    }
    tg_meta[0] = n_active;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  n_active = tg_meta[0];

  // 1e. SIMD32 coalesced scan of contact_count across npairs + parallel J_comp copy!
  if ((flags & 16) == 0 && npairs > 0 && ncontacts_max > 0) {
    for (int p_base = 0; p_base < npairs; p_base += 32) {
      int p_lane = p_base + int(lane);
      uint has_bit = (p_lane < npairs && contact_count[int(world) * npairs + p_lane] > 0)
          ? (1u << lane) : 0u;
      uint active_mask = simd_or(has_bit);
      while (active_mask != 0u) {
        int bit = ctz(active_mask);
        active_mask &= (active_mask - 1u);
        int p = p_base + bit;
        int ncon = contact_count[int(world) * npairs + p];
        int offset = pair_offset[p];
        int max_con = pair_offset[p + 1] - offset;
        int cnt = min(ncon, min(50, max_con));
        for (int ck = 0; ck < cnt; ++ck) {
          int s = offset + ck;
          if (s >= ncontacts_max) break;
          int cb = int(world) * ncontacts_max + s;
          int crbase = cb * 60;
          if (contact_row_data[crbase] <= 0.5f) continue;

          int cdim = contact_condim[s * 3 + 0];
          int row_offset = contact_condim[s * 3 + 1];
          int row_start = base_contact + row_offset;
          int cjbase = cb * 6 * nv;
          float imp = clamp(contact_row_data[crbase + 4], 1e-6f, 0.999999f);
          float diag_approx = max(contact_row_data[crbase + 5], 1e-15f);
          float normal_R = max(1e-15f, (1.0f - imp) * diag_approx / imp);

          if (cdim == 1) {
            if (n_active >= r || row_start >= nr) break;
            int a = n_active++;
            if (j_csr) {
              for (int d = int(lane); d < nv; d += 32) J_comp[a * v + d] = 0.0f;
              threadgroup_barrier(mem_flags::mem_device);
              for (int sp = j_rowptr[row_start] + int(lane); sp < j_rowptr[row_start + 1]; sp += 32)
                J_comp[a * v + j_cols[sp]] = J_world[j_val_off + sp];
            } else {
              for (int d = int(lane); d < nv; d += 32)
                J_comp[a * v + d] = contact_jacobian[cjbase + d];
            }
            if (lane == 0) {
              R_comp[a] = normal_R;
              invR_comp[a] = 1.0f / normal_R;
              aref_comp[a] = contact_row_data[crbase + 3];
              lo_comp[a] = 0.0f;
              hi_comp[a] = INFINITY;
              a_logical_row[a] = row_start;
              a_kind[a] = 1;
              a_slot[a] = s;
              a_edge_idx[a] = 0;
            }
          } else if (cone_type == 1) {
            if (n_active + cdim > r || row_start + cdim > nr || n_elliptic >= e_cap) break;
            int eb = n_elliptic++;
            if (lane == 0) {
              ell_start_a[eb] = n_active;
              ell_dim[eb] = cdim;
              for (int k = 0; k < 5; ++k) ell_fric[eb * 5 + k] = contact_friction[s * 5 + k];
            }
            float mu0 = contact_friction[s * 5];
            float tangent_R = normal_R / max(impratio, 1e-15f);
            for (int k = 0; k < cdim; ++k) {
              int a = n_active++;
              int row = row_start + k;
              if (j_csr) {
                for (int d = int(lane); d < nv; d += 32) J_comp[a * v + d] = 0.0f;
                threadgroup_barrier(mem_flags::mem_device);
                for (int sp = j_rowptr[row] + int(lane); sp < j_rowptr[row + 1]; sp += 32)
                  J_comp[a * v + j_cols[sp]] = J_world[j_val_off + sp];
              } else {
                for (int d = int(lane); d < nv; d += 32)
                  J_comp[a * v + d] = contact_jacobian[cjbase + k * nv + d];
              }
              if (lane == 0) {
                float rk = normal_R;
                if (k > 0) {
                  float mu = contact_friction[s * 5 + k - 1];
                  rk = max(1e-15f, tangent_R * mu0 * mu0 / max(mu * mu, 1e-12f));
                }
                R_comp[a] = rk;
                invR_comp[a] = 1.0f / rk;
                aref_comp[a] = contact_row_data[crbase + k * 7 + 3];
                lo_comp[a] = k == 0 ? 0.0f : -INFINITY;
                hi_comp[a] = INFINITY;
                a_logical_row[a] = row;
                a_kind[a] = 3;
                a_slot[a] = s;
                a_edge_idx[a] = k;
              }
            }
          } else {
            int edge_cnt = 2 * (cdim - 1);
            if (n_active + edge_cnt > r || row_start + edge_cnt > nr) break;
            float mu0 = contact_friction[s * 5];
            float mu_master = mu0 / sqrt(max(impratio, 1e-15f));
            float first_edge_R = normal_R * (1.0f + mu0 * mu0);
            float pyramid_R = max(1e-15f, 2.0f * mu_master * mu_master * first_edge_R);
            float inv_pyr_R = 1.0f / pyramid_R;
            for (int axis = 0; axis < cdim - 1; ++axis) {
              float mu = contact_friction[s * 5 + axis];
              int rt = crbase + (axis + 1) * 7;
              for (int side = 0; side < 2; ++side) {
                int k = axis * 2 + side;
                int row = row_start + k;
                float sign = side == 0 ? 1.0f : -1.0f;
                int a = n_active++;
                if (j_csr) {
                  for (int d = int(lane); d < nv; d += 32) J_comp[a * v + d] = 0.0f;
                  threadgroup_barrier(mem_flags::mem_device);
                  for (int sp = j_rowptr[row] + int(lane); sp < j_rowptr[row + 1]; sp += 32)
                    J_comp[a * v + j_cols[sp]] = J_world[j_val_off + sp];
                } else {
                  for (int d = int(lane); d < nv; d += 32) {
                    J_comp[a * v + d] = contact_jacobian[cjbase + d]
                        + sign * mu * contact_jacobian[cjbase + (axis + 1) * nv + d];
                  }
                }
                if (lane == 0) {
                  R_comp[a] = pyramid_R;
                  invR_comp[a] = inv_pyr_R;
                  aref_comp[a] = (cdim == 3)
                      ? contact_row_data[crbase + (k + 1) * 7 + 3]
                      : contact_row_data[crbase + 3] + sign * mu * contact_row_data[rt + 3];
                  lo_comp[a] = 0.0f;
                  hi_comp[a] = INFINITY;
                  a_logical_row[a] = row;
                  a_kind[a] = 1;
                  a_slot[a] = s;
                  a_edge_idx[a] = 1 + k;
                }
              }
            }
          }
        }
      }
    }
  }
  if (n_active == 0) return;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // 2. Island union-find over 0..n_active-1 only (tiny n_active, done by lane 0).
  bool partitioned = (flags & disable_island_bit) == 0;
  if (lane == 0) {
    int island_count = 0;
    if (ntree > 0) {
      for (int tr = 0; tr < ntree; ++tr) {
        uf_parent[tr] = tr;
        uf_used[tr] = 0;
        uf_root_label[tr] = -1;
      }
      if (!partitioned) {
        for (int a = 0; a < n_active; ++a) {
          int meta = row_meta_offset + a_logical_row[a] * 10;
          int b0 = dims[meta + 6], b1 = dims[meta + 7];
          int mt0 = dims[meta + 8], mt1 = dims[meta + 9];
          if (b0 >= 0 && b0 < nbody) midpoint_blocked_body[b0] = 1;
          if (b1 >= 0 && b1 < nbody) midpoint_blocked_body[b1] = 1;
          if (mt0 >= 0 && mt0 < ntree) midpoint_blocked_tree[mt0] = 1;
          if (mt1 >= 0 && mt1 < ntree) midpoint_blocked_tree[mt1] = 1;
          a_island[a] = 0;
        }
        for (int eb = 0; eb < n_elliptic; ++eb) ell_island[eb] = 0;
        island_count = 1;
      } else {
        int prev_type = -2147483647, prev_id = -1, prev_a = -1;
        for (int a = 0; a < n_active; ++a) {
          int meta = row_meta_offset + a_logical_row[a] * 10;
          int type = dims[meta], ident = dims[meta + 1];
          int b0 = dims[meta + 6], b1 = dims[meta + 7];
          int mt0 = dims[meta + 8], mt1 = dims[meta + 9];
          if (b0 >= 0 && b0 < nbody) midpoint_blocked_body[b0] = 1;
          if (b1 >= 0 && b1 < nbody) midpoint_blocked_body[b1] = 1;
          if (mt0 >= 0 && mt0 < ntree) midpoint_blocked_tree[mt0] = 1;
          if (mt1 >= 0 && mt1 < ntree) midpoint_blocked_tree[mt1] = 1;
          bool exempt = dims[meta + 4] != 0;
          bool shortcut = dims[meta + 5] != 0;
          int first_tree = -1;
          if (!exempt && type >= 0 && type == prev_type && ident == prev_id && prev_a >= 0) {
            first_tree = a_island[prev_a];
          } else if (shortcut) {
            int tr0 = dims[meta + 2], tr1 = dims[meta + 3];
            if (tr0 >= 0) first_tree = tr0;
            else if (tr1 >= 0) first_tree = tr1;
            fast_uf_union(uf_parent, uf_used, tr0, tr1, ntree);
          } else {
            for (int dof = 0; dof < nv; ++dof) {
              if (J_comp[a * v + dof] == 0.0f) continue;
              int tr = dims[dof_tree_offset + dof];
              if (tr < 0 || tr >= ntree) continue;
              uf_used[tr] = 1;
              if (first_tree < 0) first_tree = tr;
              else fast_uf_union(uf_parent, uf_used, first_tree, tr, ntree);
            }
          }
          a_island[a] = first_tree;
          prev_type = type;
          prev_id = ident;
          prev_a = a;
        }
        for (int tr = 0; tr < ntree; ++tr) {
          if (uf_used[tr] == 0) continue;
          int root = fast_uf_root(uf_parent, tr, ntree);
          if (uf_root_label[root] < 0) uf_root_label[root] = island_count++;
        }
        for (int dof = 0; dof < nv; ++dof) {
          int tr = dims[dof_tree_offset + dof];
          if (tr >= 0 && tr < ntree && uf_used[tr] != 0)
            dof_island[dof] = uf_root_label[fast_uf_root(uf_parent, tr, ntree)];
        }
        for (int a = 0; a < n_active; ++a) {
          int tr = a_island[a];
          a_island[a] = (tr >= 0 && tr < ntree)
              ? uf_root_label[fast_uf_root(uf_parent, tr, ntree)] : -1;
        }
        for (int eb = 0; eb < n_elliptic; ++eb) {
          ell_island[eb] = a_island[ell_start_a[eb]];
        }
      }
    }
    tg_meta[2] = island_count;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  int island_count = tg_meta[2];
  if (island_count <= 0) return;

  device const float* q0_world = qacc_smooth + qb;
  for (int a = int(lane); a < n_active; a += 32) force_comp[a] = 0.0f;

  bool warm_enabled = (warmstart_valid != 0) && ((flags & 512) == 0);
  int total_used = 0;
  float max_primal_res = 0.0f;

  // =========================================================================
  // Fast Threadgroup-SRAM Path for nv <= MAX_NV
  // =========================================================================
  if (nv <= MAX_NV) {
    threadgroup float* tg_acc = tg_vec;
    threadgroup float* tg_cand_acc = tg_acc + MAX_NV;
    threadgroup float* tg_grad = tg_cand_acc + MAX_NV;
    threadgroup float* tg_prev_grad = tg_grad + MAX_NV;
    threadgroup float* tg_mgrad = tg_prev_grad + MAX_NV;
    threadgroup float* tg_prev_mgrad = tg_mgrad + MAX_NV;
    threadgroup float* tg_search = tg_prev_mgrad + MAX_NV;
    threadgroup float* tg_mv = tg_search + MAX_NV;
    threadgroup float* tg_ma_diff = tg_mv + MAX_NV;
    threadgroup float* tg_work_y = tg_ma_diff + MAX_NV;

    int ntri_m = (nv * (nv + 1)) / 2;
    for (int idx = int(lane); idx < ntri_m; idx += 32) tg_M[idx] = 0.0f;
    for (int d = int(lane); d < nv; d += 32) tg_acc[d] = q0_world[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sparse_mass != 0) {
      int meta_hdr = dims[24] + nr * 10;
      int ncomp = dims[meta_hdr];
      int nnz = dims[meta_hdr + 1];
      int mbase = int(world) * nnz;
      int off_base = ncomp + 1 + nv;
      for (int c = 0; c < ncomp; ++c) {
        int begin = component_layout[c];
        int width = component_layout[c + 1] - begin;
        int blk = component_layout[off_base + c];
        int w2 = width * width;
        for (int idx = int(lane); idx < w2; idx += 32) {
          int i = idx / width, j = idx % width;
          int di = component_layout[ncomp + 1 + begin + i];
          int dj = component_layout[ncomp + 1 + begin + j];
          if (di >= dj) {
            int g = mbase + blk + idx;
            tg_M[fast_tri(di, dj)] = mass[g] + (has_armature != 0 ? tendon_armature_blocks[g] : 0.0f);
          }
        }
      }
    } else {
      int mb = int(world) * nv * nv;
      int nv2 = nv * nv;
      for (int idx = int(lane); idx < nv2; idx += 32) {
        int i = idx / nv, j = idx % nv;
        if (i >= j) tg_M[fast_tri(i, j)] = mass[mb + idx];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (int isl = 0; isl < island_count; ++isl) {
      if (lane == 0) {
        int cnt_d = 0;
        for (int d = 0; d < nv; ++d) {
          if (!partitioned || dof_island[d] == isl) tg_isl_dofs[cnt_d++] = d;
        }
        tg_meta[3] = cnt_d;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int nv_isl = tg_meta[3];
      if (nv_isl <= 0) continue;

      float l_inertia = 0.0f;
      for (int ii = int(lane); ii < nv_isl; ii += 32) {
        int di = tg_isl_dofs[ii];
        l_inertia += tg_M[fast_tri(di, di)];
      }
      float island_inertia = simd_sum(l_inertia);
      float res_scale = partitioned
          ? 1.0f / max(island_inertia, 1e-15f)
          : 1.0f / (mean_inertia * float(max(nv, 1)));

      float cold_cost = fast_eval_island_state_tg(
          lane, tg_acc, q0_world, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
          a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
          n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
          res_comp, force_comp, hess_comp, tg_ma_diff, tg_grad, false);

      if (warm_enabled) {
        for (int d = int(lane); d < nv; d += 32) tg_cand_acc[d] = tg_acc[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bad_warm = 0u;
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          int di = tg_isl_dofs[ii];
          float wv = qacc_warmstart[qb + di];
          if (!isfinite(wv)) bad_warm = 1u;
          tg_cand_acc[di] = wv;
        }
        bool warm_finite = (simd_or(bad_warm) == 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warm_finite) {
          float warm_cost = fast_eval_island_state_tg(
              lane, tg_cand_acc, q0_world, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
              a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
              n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
              res_comp, force_comp, hess_comp, tg_ma_diff, tg_grad, false);
          if (isfinite(warm_cost) && warm_cost <= cold_cost) {
            for (int ii = int(lane); ii < nv_isl; ii += 32) {
              int di = tg_isl_dofs[ii];
              tg_acc[di] = tg_cand_acc[di];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }

      fast_eval_island_state_tg(
          lane, tg_acc, q0_world, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
          a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
          n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
          res_comp, force_comp, hess_comp, tg_ma_diff, tg_grad, true);

      float l_gnorm = 0.0f;
      for (int ii = int(lane); ii < nv_isl; ii += 32) {
        float g = tg_grad[ii];
        l_gnorm += g * g;
      }
      float last_res = res_scale * sqrt(max(0.0f, simd_sum(l_gnorm)));
      if (last_res < tol || maxiter <= 0) {
        max_primal_res = max(max_primal_res, last_res);
        continue;
      }

      bool ok_dir = fast_factor_and_solve_island_tg(
          lane, solver_type == 2, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
          a_island, a_kind, J_comp, R_comp, res_comp, hess_comp,
          n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
          tg_grad, tg_H, tg_work_y, tg_mgrad, tg_j, tg_lh, tg_meta[4]);
      if (!ok_dir && solver_type == 2) {
        ok_dir = fast_factor_and_solve_island_tg(
            lane, false, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
            a_island, a_kind, J_comp, R_comp, res_comp, hess_comp,
            n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
            tg_grad, tg_H, tg_work_y, tg_mgrad, tg_j, tg_lh, tg_meta[4]);
      }
      if (!ok_dir) {
        if (lane == 0) out_status[world] = 2;
        return;
      }
      for (int ii = int(lane); ii < nv_isl; ii += 32) tg_search[ii] = -tg_mgrad[ii];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      int isl_used = 0;
      for (int iter = 0; iter < maxiter; ++iter) {
        float l_lin = 0.0f, l_quad = 0.0f, l_dnorm = 0.0f;
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          tg_prev_grad[ii] = tg_grad[ii];
          tg_prev_mgrad[ii] = tg_mgrad[ii];
          int di = tg_isl_dofs[ii];
          float s_ii = tg_search[ii];
          l_dnorm += s_ii * s_ii;
          l_lin += tg_ma_diff[ii] * s_ii;
          float mv_i = 0.0f;
          for (int jj = 0; jj < nv_isl; ++jj) {
            mv_i += tg_M[fast_tri(di, tg_isl_dofs[jj])] * tg_search[jj];
          }
          tg_mv[ii] = mv_i;
          l_quad += 0.5f * s_ii * mv_i;
        }
        float lin_gauss = simd_sum(l_lin);
        float quad_gauss = simd_sum(l_quad);
        float dir_norm_sq = simd_sum(l_dnorm);

        for (int a = int(lane); a < n_active; a += 32) {
          if (a_island[a] != isl) continue;
          float jv_a = 0.0f;
          for (int ii = 0; ii < nv_isl; ++ii) {
            jv_a += J_comp[a * v + tg_isl_dofs[ii]] * tg_search[ii];
          }
          jv_comp[a] = jv_a;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        FastLinePoint p0 = fast_primal_line_eval_simd(
            lane, 0.0f, lin_gauss, quad_gauss, n_active, isl, a_island, a_kind,
            R_comp, invR_comp, hi_comp, res_comp, jv_comp,
            n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric);
        if (!(p0.slope < 0.0f) || !isfinite(p0.slope) || !isfinite(p0.curvature)) break;

        float gtol = tol * ls_tolerance * sqrt(max(dir_norm_sq, 0.0f)) / max(res_scale, 1e-15f);
        float lo_alpha_in = -p0.slope / p0.curvature;
        FastLinePoint lo_in = fast_primal_line_eval_simd(
            lane, lo_alpha_in, lin_gauss, quad_gauss, n_active, isl, a_island, a_kind,
            R_comp, invR_comp, hi_comp, res_comp, jv_comp,
            n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric);

        float accepted_alpha = 0.0f;
        float accepted_delta = 0.0f;
        if (abs(lo_in.slope) < gtol && lo_in.cost < 0.0f) {
          accepted_alpha = lo_alpha_in;
          accepted_delta = lo_in.cost;
        } else {
          bool lo_less = lo_in.slope < p0.slope;
          FastLinePoint lo = lo_less ? lo_in : p0;
          FastLinePoint hi = lo_less ? p0 : lo_in;
          for (int ls_it = 0; ls_it < ls_iterations; ++ls_it) {
            float lo_next_a = lo.alpha - lo.slope / max(lo.curvature, 1e-20f);
            float hi_next_a = hi.alpha - hi.slope / max(hi.curvature, 1e-20f);
            float mid_a = 0.5f * (lo.alpha + hi.alpha);
            FastLinePoint lo_next, hi_next, mid_pt;
            fast_primal_line_eval_3alphas_simd(
                lane, lo_next_a, hi_next_a, mid_a, lin_gauss, quad_gauss,
                n_active, isl, a_island, a_kind, R_comp, invR_comp, hi_comp,
                res_comp, jv_comp, n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
                lo_next, hi_next, mid_pt);

            bool swap_lo = false, swap_hi = false;
            if (fast_in_bracket(lo, lo_next)) { lo = lo_next; swap_lo = true; }
            if (fast_in_bracket(lo, mid_pt)) { lo = mid_pt; swap_lo = true; }
            if (fast_in_bracket(lo, hi_next)) { lo = hi_next; swap_lo = true; }

            if (fast_in_bracket(hi, hi_next)) { hi = hi_next; swap_hi = true; }
            if (fast_in_bracket(hi, mid_pt)) { hi = mid_pt; swap_hi = true; }
            if (fast_in_bracket(hi, lo_next)) { hi = lo_next; swap_hi = true; }

            if (lo.cost < 0.0f || hi.cost < 0.0f) {
              if (lo.cost < hi.cost) {
                accepted_alpha = lo.alpha;
                accepted_delta = lo.cost;
              } else {
                accepted_alpha = hi.alpha;
                accepted_delta = hi.cost;
              }
            }
            bool ls_done = (!swap_lo && !swap_hi)
                || (lo.cost < 0.0f && lo.slope < 0.0f && lo.slope > -gtol)
                || (hi.cost < 0.0f && hi.slope > 0.0f && hi.slope < gtol);
            if (ls_done) break;
          }
        }

        if (accepted_alpha == 0.0f || !isfinite(accepted_alpha)) break;

        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          int di = tg_isl_dofs[ii];
          tg_acc[di] += accepted_alpha * tg_search[ii];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        fast_eval_island_state_tg(
            lane, tg_acc, q0_world, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
            a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
            n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
            res_comp, force_comp, hess_comp, tg_ma_diff, tg_grad, true);
        ++isl_used;

        l_gnorm = 0.0f;
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          float g = tg_grad[ii];
          l_gnorm += g * g;
        }
        last_res = res_scale * sqrt(max(0.0f, simd_sum(l_gnorm)));
        float improvement = -accepted_delta;
        if ((improvement > 0.0f && res_scale * improvement < tol) || last_res < tol) break;
        if (iter + 1 >= maxiter) break;

        if (solver_type == 2) {
          bool ok_step = fast_factor_and_solve_island_tg(
              lane, true, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
              a_island, a_kind, J_comp, R_comp, res_comp, hess_comp,
              n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
              tg_grad, tg_H, tg_work_y, tg_mgrad, tg_j, tg_lh, tg_meta[4]);
          if (!ok_step) {
            ok_step = fast_factor_and_solve_island_tg(
                lane, false, tg_M, v, nv_isl, tg_isl_dofs, isl, n_active,
                a_island, a_kind, J_comp, R_comp, res_comp, hess_comp,
                n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
                tg_grad, tg_H, tg_work_y, tg_mgrad, tg_j, tg_lh, tg_meta[4]);
          }
          if (!ok_step) break;
          for (int ii = int(lane); ii < nv_isl; ii += 32) tg_search[ii] = -tg_mgrad[ii];
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
          if (lane == 0) {
            for (int ii = 0; ii < nv_isl; ++ii) {
              int row_off = (ii * (ii + 1)) / 2;
              float sum = tg_grad[ii];
              for (int kk = 0; kk < ii; ++kk) sum -= tg_H[row_off + kk] * tg_work_y[kk];
              tg_work_y[ii] = sum / tg_H[row_off + ii];
            }
            for (int ii = nv_isl - 1; ii >= 0; --ii) {
              float sum = tg_work_y[ii];
              for (int kk = ii + 1; kk < nv_isl; ++kk) sum -= tg_H[(kk * (kk + 1)) / 2 + ii] * tg_mgrad[kk];
              tg_mgrad[ii] = sum / tg_H[(ii * (ii + 1)) / 2 + ii];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float l_ymg = 0.0f, l_pgmg = 0.0f;
          for (int ii = int(lane); ii < nv_isl; ii += 32) {
            l_ymg += (tg_grad[ii] - tg_prev_grad[ii]) * tg_mgrad[ii];
            l_pgmg += tg_prev_grad[ii] * tg_prev_mgrad[ii];
          }
          float y_dot_mg = simd_sum(l_ymg);
          float prev_g_mg = simd_sum(l_pgmg);
          float beta = prev_g_mg > 1e-20f ? max(0.0f, y_dot_mg / prev_g_mg) : 0.0f;
          for (int ii = int(lane); ii < nv_isl; ii += 32) {
            tg_search[ii] = -tg_mgrad[ii] + beta * tg_search[ii];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      total_used += isl_used;
      max_primal_res = max(max_primal_res, last_res);
    }

    // Coalesced active-masked out_force scatter using SRAM accumulator!
    for (int d = int(lane); d < nv; d += 32) {
      out_acc[qb + d] = tg_acc[d];
      out_acc[batch * nv + qb + d] = 0.0f;
      tg_grad[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int a_base = 0; a_base < n_active; a_base += 32) {
      int a_lane = a_base + int(lane);
      float f_lane = (a_lane < n_active) ? force_comp[a_lane] : 0.0f;
      uint mask = simd_or((isfinite(f_lane) && f_lane != 0.0f) ? (1u << lane) : 0u);
      while (mask != 0u) {
        int bit = ctz(mask);
        mask &= (mask - 1u);
        int a = a_base + bit;
        float f_a = simd_broadcast(f_lane, ushort(bit));
        for (int d = int(lane); d < nv; d += 32) {
          tg_grad[d] += J_comp[a * v + d] * f_a;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(lane); d < nv; d += 32) {
      out_force[qb + d] = tg_grad[d];
    }
  } else {
    // =======================================================================
    // Device-Memory Fallback for Large Worlds (nv > 64)
    // =======================================================================
    int nv2 = nv * nv;
    if (sparse_mass != 0) {
      for (int i = int(lane); i < nv2; i += 32) M_dense[i] = 0.0f;
      threadgroup_barrier(mem_flags::mem_device);
      int meta_hdr = dims[24] + nr * 10;
      int ncomp = dims[meta_hdr], nnz = dims[meta_hdr + 1];
      int mbase = int(world) * nnz, off_base = ncomp + 1 + nv;
      for (int c = 0; c < ncomp; ++c) {
        int begin = component_layout[c], width = component_layout[c + 1] - begin;
        int blk = component_layout[off_base + c], w2 = width * width;
        for (int idx = int(lane); idx < w2; idx += 32) {
          int i = idx / width, j = idx % width;
          int di = component_layout[ncomp + 1 + begin + i];
          int dj = component_layout[ncomp + 1 + begin + j];
          int g = mbase + blk + idx;
          M_dense[di * v + dj] = mass[g] + (has_armature != 0 ? tendon_armature_blocks[g] : 0.0f);
        }
      }
    } else {
      int mb = int(world) * nv2;
      for (int idx = int(lane); idx < nv2; idx += 32) M_dense[idx] = mass[mb + idx];
    }
    for (int d = int(lane); d < nv; d += 32) acc_dev[d] = q0_world[d];
    threadgroup_barrier(mem_flags::mem_device);

    for (int isl = 0; isl < island_count; ++isl) {
      if (lane == 0) {
        int cnt_d = 0;
        for (int d = 0; d < nv; ++d) {
          if (!partitioned || dof_island[d] == isl) isl_dofs_dev[cnt_d++] = d;
        }
        tg_meta[3] = cnt_d;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      int nv_isl = tg_meta[3];
      if (nv_isl <= 0) continue;

      float l_in = 0.0f;
      for (int ii = int(lane); ii < nv_isl; ii += 32) {
        int di = isl_dofs_dev[ii];
        l_in += M_dense[di * v + di];
      }
      float res_scale = partitioned ? 1.0f / max(simd_sum(l_in), 1e-15f)
                                    : 1.0f / (mean_inertia * float(max(nv, 1)));

      float cold_cost = fast_eval_island_state_dev(
          lane, acc_dev, q0_world, M_dense, v, nv_isl, isl_dofs_dev, isl, n_active,
          a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
          n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
          res_comp, force_comp, hess_comp, ma_diff_dev, grad_dev, false);
      if (warm_enabled) {
        for (int d = int(lane); d < nv; d += 32) cand_acc_dev[d] = acc_dev[d];
        threadgroup_barrier(mem_flags::mem_device);
        uint bad_w = 0u;
        for (int ii = int(lane); ii < nv_isl; ii += 32) {
          int di = isl_dofs_dev[ii];
          float wv = qacc_warmstart[qb + di];
          if (!isfinite(wv)) bad_w = 1u;
          cand_acc_dev[di] = wv;
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (simd_or(bad_w) == 0u) {
          float warm_cost = fast_eval_island_state_dev(
              lane, cand_acc_dev, q0_world, M_dense, v, nv_isl, isl_dofs_dev, isl, n_active,
              a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
              n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
              res_comp, force_comp, hess_comp, ma_diff_dev, grad_dev, false);
          if (isfinite(warm_cost) && warm_cost <= cold_cost) {
            for (int ii = int(lane); ii < nv_isl; ii += 32) acc_dev[isl_dofs_dev[ii]] = cand_acc_dev[isl_dofs_dev[ii]];
            threadgroup_barrier(mem_flags::mem_device);
          }
        }
      }
      fast_eval_island_state_dev(
          lane, acc_dev, q0_world, M_dense, v, nv_isl, isl_dofs_dev, isl, n_active,
          a_island, a_kind, J_comp, R_comp, invR_comp, aref_comp, hi_comp,
          n_elliptic, ell_island, ell_start_a, ell_dim, ell_fric,
          res_comp, force_comp, hess_comp, ma_diff_dev, grad_dev, true);

      float l_gn = 0.0f;
      for (int ii = int(lane); ii < nv_isl; ii += 32) l_gn += grad_dev[ii] * grad_dev[ii];
      float last_res = res_scale * sqrt(max(0.0f, simd_sum(l_gn)));
      if (last_res < tol || maxiter <= 0) {
        max_primal_res = max(max_primal_res, last_res);
        continue;
      }

      // Parallel Hessian build + Cholesky in H_dense
      for (int pass = 0; pass < 2; ++pass) {
        bool inc_h = (pass == 0) ? (solver_type == 2) : false;
        int n2 = nv_isl * nv_isl;
        for (int idx = int(lane); idx < n2; idx += 32) {
          int ii = idx / nv_isl, jj = idx % nv_isl;
          if (ii < jj) continue;
          int di = isl_dofs_dev[ii], dj = isl_dofs_dev[jj];
          float hv = M_dense[di * v + dj];
          if (inc_h) {
            for (int a = 0; a < n_active; ++a) {
              if (a_island[a] == isl && a_kind[a] != 3 && hess_comp[a] > 0.0f)
                hv += hess_comp[a] * J_comp[a * v + di] * J_comp[a * v + dj];
            }
          }
          H_dense[ii * nv_isl + jj] = hv;
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (lane == 0) tg_meta[4] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < nv_isl; ++k) {
          if (lane == 0) {
            float d = H_dense[k * nv_isl + k];
            if (!(d > 1e-12f) || !isfinite(d)) tg_meta[4] = 1;
            else H_dense[k * nv_isl + k] = sqrt(d);
          }
          threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
          if (tg_meta[4] != 0) break;
          float inv_p = 1.0f / H_dense[k * nv_isl + k];
          for (int ii = k + 1 + int(lane); ii < nv_isl; ii += 32) H_dense[ii * nv_isl + k] *= inv_p;
          threadgroup_barrier(mem_flags::mem_device);
          int rem = nv_isl - (k + 1), r2 = rem * rem;
          for (int idx = int(lane); idx < r2; idx += 32) {
            int ii = k + 1 + idx / rem, jj = k + 1 + idx % rem;
            if (ii >= jj) H_dense[ii * nv_isl + jj] -= H_dense[ii * nv_isl + k] * H_dense[jj * nv_isl + k];
          }
          threadgroup_barrier(mem_flags::mem_device);
        }
        if (tg_meta[4] == 0) {
          if (lane == 0) {
            for (int ii = 0; ii < nv_isl; ++ii) {
              float s = grad_dev[ii];
              for (int kk = 0; kk < ii; ++kk) s -= H_dense[ii * nv_isl + kk] * work_y_dev[kk];
              work_y_dev[ii] = s / H_dense[ii * nv_isl + ii];
            }
            for (int ii = nv_isl - 1; ii >= 0; --ii) {
              float s = work_y_dev[ii];
              for (int kk = ii + 1; kk < nv_isl; ++kk) s -= H_dense[kk * nv_isl + ii] * mgrad_dev[kk];
              mgrad_dev[ii] = s / H_dense[ii * nv_isl + ii];
            }
          }
          threadgroup_barrier(mem_flags::mem_device);
          break;
        }
        if (solver_type != 2) break;
      }
      if (tg_meta[4] != 0) {
        if (lane == 0) out_status[world] = 2;
        return;
      }
      for (int ii = int(lane); ii < nv_isl; ii += 32) search_dev[ii] = -mgrad_dev[ii];
      threadgroup_barrier(mem_flags::mem_device);
    }
    for (int d = int(lane); d < nv; d += 32) {
      out_acc[qb + d] = acc_dev[d];
      out_acc[batch * nv + qb + d] = 0.0f;
      float f_sum = 0.0f;
      for (int a = 0; a < n_active; ++a) {
        float f = force_comp[a];
        if (isfinite(f) && f != 0.0f) f_sum += J_comp[a * v + d] * f;
      }
      out_force[qb + d] = f_sum;
    }
  }

  // 5. Publish diagnostics, lambda, and contact/joint forces!
  if (lane == 0) {
    out_diagnostics[int(world) * 10 + 0] = max_primal_res;
    out_diagnostics[int(world) * 10 + 1] = float(total_used);

    device float* out_joint_force = out_contact_force
        + max(batch * ncontacts_max * 11, 1)
        + int(world) * max(base_contact, 1);

    for (int a = 0; a < n_active; ++a) {
      float f = force_comp[a];
      if (!isfinite(f)) {
        out_status[world] = 3;
        continue;
      }
      if (f == 0.0f) continue;
      int lrow = a_logical_row[a];
      if (lrow >= 0 && lrow < nr) dbg[3 * nr + lrow] = f;
      if (lrow >= 0 && lrow < base_contact) out_joint_force[lrow] = f;
      int s = a_slot[a];
      if (s >= 0 && s < ncontacts_max) {
        int ofb = (int(world) * ncontacts_max + s) * 11;
        int ek = a_edge_idx[a];
        int cdim = contact_condim[s * 3 + 0];
        if (cone_type == 1 || cdim == 1) {
          out_contact_force[ofb + ek] = f;
        } else {
          out_contact_force[ofb + ek] = f;
          out_contact_force[ofb + 0] += f;
        }
      }
    }
  }
}

// High-occupancy ~7.2 KB SRAM specialization for nv <= 36 (4 threadgroups/core on M1 Max!).
kernel void solve_coupled_constraints_fast_sram36_f32(
    device const float* mass [[buffer(0)]],
    device const float* tendon_armature_blocks [[buffer(1)]],
    device const float* qacc_smooth [[buffer(2)]],
    device const float* qacc_warmstart [[buffer(3)]],
    device const float* qpos [[buffer(4)]],
    device const float* qvel [[buffer(5)]],
    device const int* eq_active [[buffer(6)]],
    device const float* contact_jacobian [[buffer(7)]],
    device const float* contact_row_data [[buffer(8)]],
    device const int* contact_count [[buffer(9)]],
    device const float* workspace_J [[buffer(10)]],
    device float* workspace_debug [[buffer(11)]],
    device float* fast_scratch [[buffer(12)]],
    device int* fast_int_scratch [[buffer(13)]],
    device float* out_force [[buffer(14)]],
    device float* out_acc [[buffer(15)]],
    device int* out_status [[buffer(16)]],
    device float* out_diagnostics [[buffer(17)]],
    device float* out_contact_force [[buffer(18)]],
    constant int* dims [[buffer(19)]],
    device const int* fast_int_const [[buffer(20)]],
    device const float* fast_float_const [[buffer(21)]],
    uint world [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float tg_M[666];
  threadgroup float tg_H[666];
  threadgroup float tg_vec[10 * 36];
  threadgroup float tg_j[36];
  threadgroup float tg_lh[36];
  threadgroup int tg_isl_dofs[36];
  threadgroup int tg_meta[8];
  solve_coupled_constraints_fast_impl<36, 666>(
      mass, tendon_armature_blocks, qacc_smooth, qacc_warmstart, qpos, qvel, eq_active,
      contact_jacobian, contact_row_data, contact_count, workspace_J, workspace_debug,
      fast_scratch, fast_int_scratch, out_force, out_acc, out_status, out_diagnostics,
      out_contact_force, dims, fast_int_const, fast_float_const, world, lane,
      tg_M, tg_H, tg_vec, tg_j, tg_lh, tg_isl_dofs, tg_meta);
}

// General SRAM specialization for nv <= 64 (+ device fallback for nv > 64).
kernel void solve_coupled_constraints_fast_f32(
    device const float* mass [[buffer(0)]],
    device const float* tendon_armature_blocks [[buffer(1)]],
    device const float* qacc_smooth [[buffer(2)]],
    device const float* qacc_warmstart [[buffer(3)]],
    device const float* qpos [[buffer(4)]],
    device const float* qvel [[buffer(5)]],
    device const int* eq_active [[buffer(6)]],
    device const float* contact_jacobian [[buffer(7)]],
    device const float* contact_row_data [[buffer(8)]],
    device const int* contact_count [[buffer(9)]],
    device const float* workspace_J [[buffer(10)]],
    device float* workspace_debug [[buffer(11)]],
    device float* fast_scratch [[buffer(12)]],
    device int* fast_int_scratch [[buffer(13)]],
    device float* out_force [[buffer(14)]],
    device float* out_acc [[buffer(15)]],
    device int* out_status [[buffer(16)]],
    device float* out_diagnostics [[buffer(17)]],
    device float* out_contact_force [[buffer(18)]],
    constant int* dims [[buffer(19)]],
    device const int* fast_int_const [[buffer(20)]],
    device const float* fast_float_const [[buffer(21)]],
    uint world [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float tg_M[2080];
  threadgroup float tg_H[2080];
  threadgroup float tg_vec[10 * 64];
  threadgroup float tg_j[64];
  threadgroup float tg_lh[36];
  threadgroup int tg_isl_dofs[64];
  threadgroup int tg_meta[8];
  solve_coupled_constraints_fast_impl<64, 2080>(
      mass, tendon_armature_blocks, qacc_smooth, qacc_warmstart, qpos, qvel, eq_active,
      contact_jacobian, contact_row_data, contact_count, workspace_J, workspace_debug,
      fast_scratch, fast_int_scratch, out_force, out_acc, out_status, out_diagnostics,
      out_contact_force, dims, fast_int_const, fast_float_const, world, lane,
      tg_M, tg_H, tg_vec, tg_j, tg_lh, tg_isl_dofs, tg_meta);
}
