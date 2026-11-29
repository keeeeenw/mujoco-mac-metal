// Copyright 2026 The MuJoCo Metal contributors
// Licensed under the Apache License, Version 2.0.
#include <metal_stdlib>
using namespace metal;

inline bool transmission_actuator_awake(
    int actuator, uint world, int ntree,
    device const int* actuator_treeids,
    device const int* actuator_treenum,
    device const int* tree_awake) {
  int count = actuator_treenum[actuator];
  if (count == 1 || count == 2) {
    for (int k=0; k<count; ++k) {
      int tree = actuator_treeids[2*actuator+k];
      if (tree >= 0 && tree < ntree
          && tree_awake[int(world)*max(ntree, 1)+tree] != 0) return true;
    }
    return false;
  }
  // Pinned policy leaves world/no-tree and multi-tree actuators on the normal
  // evaluation path; only one- and two-tree rows receive a sleep shortcut.
  return true;
}

kernel void scalar_transmission_force(
    device const float* qpos [[buffer(0)]],
    device const float* qvel [[buffer(1)]],
    device const float* ctrl [[buffer(2)]],
    device const float* length_map [[buffer(3)]],
    device const float* moment_map [[buffer(4)]],
    device const int* gain_affine [[buffer(5)]],
    device const float* gainprm [[buffer(6)]],
    device const int* bias_enabled [[buffer(7)]],
    device const float* biasprm [[buffer(8)]],
    device const int* ctrl_limited [[buffer(9)]],
    device const float* ctrl_range [[buffer(10)]],
    device const int* force_limited [[buffer(11)]],
    device const float* force_range [[buffer(12)]],
    device const int* actuator_group [[buffer(13)]],
    constant int* dims [[buffer(14)]],
    device const int* actuator_treeids [[buffer(15)]],
    device const int* actuator_treenum [[buffer(16)]],
    device const int* tree_awake [[buffer(17)]],
    device const int* awake_dof_ids [[buffer(18)]],
    device const int* awake_dof_count [[buffer(19)]],
    constant int* sleep_filter [[buffer(20)]],
    device float* qfrc [[buffer(21)]],
    device float* act_force [[buffer(22)]],
    device const float* position_length [[buffer(23)]],
    device const float* actuator_gravcomp [[buffer(24)]],
    device const int* jnt_actgravcomp [[buffer(25)]],
    device const int* jnt_dofadr [[buffer(26)]],
    device const int* jnt_type [[buffer(27)]],
    constant int* gravcomp_dims [[buffer(28)]],
    uint world [[thread_position_in_grid]]) {
  int nq=dims[0], nv=dims[1], nu=dims[2];
  int actuation_disabled=dims[3], clampctrl_disabled=dims[4], disableactuator=dims[5];
  if (dims[8 + int(world)] == 0) return;
  uint qbase=world*uint(nq), vbase=world*uint(nv), ubase=world*uint(nu);
  bool filtering = sleep_filter[0] != 0;
  // Pinned mj_fwdActuation clears actuator_force for every actuator, skips
  // sleeping rows, then rebuilds qfrc_actuator from the current active moment.
  for (int d=0;d<nv;++d) qfrc[vbase+uint(d)]=0.0f;
  for (int a=0;a<nu;++a) act_force[ubase+uint(a)]=0.0f;
  for (int i=0;i<nq;++i) {
    if ((as_type<uint>(qpos[qbase+uint(i)]) & 0x7f800000u)==0x7f800000u) {
      float bad=as_type<float>(0x7fc00000u);
      for (int d=0;d<nv;++d) qfrc[vbase+uint(d)]=bad;
      for (int a=0;a<nu;++a) act_force[ubase+uint(a)]=bad;
      return;
    }
  }
  for (int i=0;i<nv;++i) {
    if ((as_type<uint>(qvel[vbase+uint(i)]) & 0x7f800000u)==0x7f800000u) {
      float bad=as_type<float>(0x7fc00000u);
      for (int d=0;d<nv;++d) qfrc[vbase+uint(d)]=bad;
      for (int a=0;a<nu;++a) act_force[ubase+uint(a)]=bad;
      return;
    }
  }
  for (int i=0;i<nu;++i) {
    if ((as_type<uint>(ctrl[ubase+uint(i)]) & 0x7f800000u)==0x7f800000u) {
      float bad=as_type<float>(0x7fc00000u);
      for (int d=0;d<nv;++d) qfrc[vbase+uint(d)]=bad;
      return;
    }
  }
  if (actuation_disabled) return;
  for (int a=0;a<nu;++a) {
    if (filtering && !transmission_actuator_awake(
        a, world, dims[6], actuator_treeids, actuator_treenum, tree_awake))
      continue;
    int group=actuator_group[a];
    if ((disableactuator & (1 << group)) != 0) continue;
    float length=0.0f, velocity=0.0f;
    if (dims[7] != 0) {
      length=position_length[ubase+uint(a)];
    } else {
      for (int q=0;q<nq;++q)
        length+=length_map[a*nq+q]*qpos[qbase+uint(q)];
    }
    int active_dofs = sleep_filter[0] != 0 ? awake_dof_count[world*3+2] : nv;
    for (int k=0;k<active_dofs;++k) {
      int d = sleep_filter[0] != 0
          ? awake_dof_ids[int(world)*max(nv,1)+k] : k;
      if (d >= 0 && d < nv) velocity+=moment_map[a*nv+d]*qvel[vbase+uint(d)];
    }
    float input=ctrl[ubase+uint(a)];
    if (!clampctrl_disabled && ctrl_limited[a]) {
      input=clamp(input,ctrl_range[2*a],ctrl_range[2*a+1]);
    }
    float gain=gainprm[3*a];
    if (gain_affine[a]) gain+=gainprm[3*a+1]*length+gainprm[3*a+2]*velocity;
    float force=gain*input;
    if (bias_enabled[a]) force+=biasprm[3*a]+biasprm[3*a+1]*length+biasprm[3*a+2]*velocity;
    if (force_limited[a]) force=clamp(force,force_range[2*a],force_range[2*a+1]);
    act_force[ubase+uint(a)]=force;
    for (int k=0;k<active_dofs;++k) {
      int d = sleep_filter[0] != 0
          ? awake_dof_ids[int(world)*max(nv,1)+k] : k;
      if (d >= 0 && d < nv) qfrc[vbase+uint(d)]+=moment_map[a*nv+d]*force;
    }
  }
  // Pinned mj_fwdActuation adds body gravity compensation after actuator
  // force projection and before joint-level actuator-force clipping.
  int njnt=gravcomp_dims[0];
  for (int j=0;j<njnt;++j) {
    if (jnt_actgravcomp[j] == 0) continue;
    int dof=jnt_dofadr[j], type=jnt_type[j];
    int count=type==0?6:(type==1?3:1);
    for (int k=0;k<count;++k) {
      int d=dof+k;
      if (d>=0 && d<nv) qfrc[vbase+uint(d)]+=actuator_gravcomp[vbase+uint(d)];
    }
  }
  for (int d=0;d<nv;++d) {
    if ((as_type<uint>(qfrc[vbase+uint(d)]) & 0x7f800000u)==0x7f800000u) {
      float bad=as_type<float>(0x7fc00000u);
      for (int k=0;k<nv;++k) qfrc[vbase+uint(k)]=bad;
      return;
    }
  }
}

kernel void cache_scalar_transmission_position(
    device const float* qpos [[buffer(0)]],
    device const float* length_map [[buffer(1)]],
    device float* position_length [[buffer(2)]],
    constant int* dims [[buffer(3)]],
    uint world [[thread_position_in_grid]]) {
  int nq=dims[0], nu=dims[2], batch=dims[3];
  if (int(world) >= batch) return;
  if (dims[4 + int(world)] == 0) return;
  int qbase=int(world)*max(nq,1);
  int length_base=int(world)*max(nu,1);
  for (int actuator=0; actuator<max(nu,1); ++actuator) {
    float length=0.0f;
    if (actuator < nu) {
      for (int q=0; q<nq; ++q)
        length+=length_map[actuator*nq+q]*qpos[qbase+q];
    }
    position_length[length_base+actuator]=length;
  }
}

// General actuator transmission kinematics for MuJoCo 3.10.0 (milestone 007).
// Pinned source: engine/engine_core_smooth.c mj_transmission. Computes
// per-actuator length, dense moment row and velocity from qpos, FK poses and
// qvel. Scalar hinge/slide joint and fixed-tendon rows use constant maps
// (identical math to the scalar fast path); ball/free gears, slider-crank and
// site transmissions are assembled state-dependently. BODY adhesion uses a
// separate kernel reading candidate-contact buffers (same-step contacts).

inline float4 ak_qmul(float4 a, float4 b) {
  return float4(a.x*b.x-dot(a.yzw,b.yzw), a.x*b.yzw+b.x*a.yzw+cross(a.yzw,b.yzw));
}
inline float3 ak_qrot(float4 q, float3 v) {
  return v + 2.0f*cross(q.yzw, cross(q.yzw, v) + q.x*v);
}
inline float4 ak_qconj(float4 q) { return float4(q.x, -q.y, -q.z, -q.w); }
inline float4 ak_qnorm(float4 q) {
  float n = sqrt(dot(q,q));
  return n > 1e-30f ? q/n : float4(1.0f,0.0f,0.0f,0.0f);
}
inline float3 ak_quat2vel(float4 q) {
  float3 axis = q.yzw;
  float s = length(axis);
  float speed = 2.0f * atan2(s, q.x);
  if (speed > 3.14159265358979f) speed -= 2.0f*3.14159265358979f;
  if (s < 1e-30f) return float3(0.0f);
  return axis * (speed / s);
}
inline float3x3 ak_quat2mat(float4 q) {
  float w=q.x, x=q.y, y=q.z, z=q.w;
  return float3x3(
    1-2*(y*y+z*z), 2*(x*y+z*w),   2*(x*z-y*w),
    2*(x*y-z*w),   1-2*(x*x+z*z), 2*(y*z+x*w),
    2*(x*z+y*w),   2*(y*z-x*w),   1-2*(x*x+y*y));
}

// Translational and angular point Jacobian column for one target DOF (0 <= d < nv).
inline void ak_point_jac_dof(float3 point, int body, int target_dof,
    device const float* body_pos, device const float* body_quat,
    device const float* anchors, device const float* axes,
    device const int* body_parentid, device const int* body_jntadr,
    device const int* body_jntnum, device const int* jnt_type,
    device const int* jnt_dofadr,
    int nbody, int njnt, int nv, int bo, int jo,
    thread float3* out_jp, thread float3* out_jr) {
  float3 jp = float3(0.0f), jr = float3(0.0f);
  if (nv > 0 && target_dof >= 0 && target_dof < nv) {
    int b = body;
    int guard = 0;
    while (b > 0 && b < nbody && guard <= nbody) {
      int ja = body_jntadr[b], jn = body_jntnum[b];
      for (int jj = 0; jj < jn; ++jj) {
        int j = ja + jj;
        if (j < 0 || j >= njnt) continue;
        int da = jnt_dofadr[j], typ = jnt_type[j];
        int nd = typ == 0 ? 6 : (typ == 1 ? 3 : 1);
        if (target_dof >= da && target_dof < da + nd) {
          int q = target_dof - da;
          float3 col = float3(0.0f), ang = float3(0.0f);
          if (typ == 2) {
            col = float3(axes[(jo+j)*3], axes[(jo+j)*3+1], axes[(jo+j)*3+2]);
          } else if (typ == 3) {
            float3 ax = float3(axes[(jo+j)*3], axes[(jo+j)*3+1], axes[(jo+j)*3+2]);
            float3 an = float3(anchors[(jo+j)*3], anchors[(jo+j)*3+1], anchors[(jo+j)*3+2]);
            col = cross(ax, point - an); ang = ax;
          } else {
            if (typ == 0 && q < 3) { col = float3(q==0, q==1, q==2); }
            else {
              int qr = typ == 0 ? q - 3 : q;
              float4 bq = float4(body_quat[(bo+b)*4], body_quat[(bo+b)*4+1], body_quat[(bo+b)*4+2], body_quat[(bo+b)*4+3]);
              float3 ax = ak_qrot(bq, float3(qr==0, qr==1, qr==2));
              ang = ax;
              float3 piv = typ == 0
                ? float3(body_pos[(bo+b)*3], body_pos[(bo+b)*3+1], body_pos[(bo+b)*3+2])
                : float3(anchors[(jo+j)*3], anchors[(jo+j)*3+1], anchors[(jo+j)*3+2]);
              col = cross(ax, point - piv);
            }
          }
          jp += col;
          jr += ang;
        }
      }
      b = body_parentid[b];
      guard++;
    }
  }
  *out_jp = jp;
  *out_jr = jr;
}

inline bool ak_is_common_ancestor_dof(
    int d, int common, int nv, device const int* dof_parentid) {
  int da = common;
  int guard = 0;
  while (da >= 0 && da < nv && guard <= nv) {
    if (da == d) return true;
    da = dof_parentid[da];
    guard++;
  }
  return false;
}

kernel void general_actuator_kinematics(
    device const float* qpos [[buffer(0)]],
    device const float* qvel [[buffer(1)]],
    device const float* body_pos [[buffer(2)]],
    device const float* body_quat [[buffer(3)]],
    device const float* site_pos [[buffer(4)]],
    device const float* site_quat [[buffer(5)]],
    device const float* joint_anchor [[buffer(6)]],
    device const float* joint_axis [[buffer(7)]],
    device const int* trntype [[buffer(8)]],
    device const int* trnid [[buffer(9)]],
    device const float* gear [[buffer(10)]],
    device const float* cranklength [[buffer(11)]],
    device const float* fixed_length_map [[buffer(12)]],
    device const float* fixed_moment_map [[buffer(13)]],
    device const int* jnt_type [[buffer(14)]],
    device const int* jnt_qposadr [[buffer(15)]],
    device const int* jnt_dofadr [[buffer(16)]],
    device const int* body_parentid [[buffer(17)]],
    device const int* body_jntadr [[buffer(18)]],
    device const int* body_jntnum [[buffer(19)]],
    device const int* body_weldid [[buffer(20)]],
    device const int* body_dofadr [[buffer(21)]],
    device const int* body_dofnum [[buffer(22)]],
    device const int* dof_parentid [[buffer(23)]],
    device const int* site_bodyid [[buffer(24)]],
    constant int* dims [[buffer(25)]],
    device float* out_length [[buffer(26)]],
    device float* out_velocity [[buffer(27)]],
    device float* out_moment [[buffer(28)]],
    uint world [[thread_position_in_grid]]) {
  int nq=dims[0], nv=dims[1], nu=dims[2];
  int nbody=dims[3], njnt=dims[4], nsite=dims[5], batch=dims[7];
  if (uint(world)>=uint(batch)) return;
  if (dims[8 + int(world)] == 0) return;
  uint qbase=uint(world)*uint(max(nq,1)), vbase=uint(world)*uint(max(nv,1));
  uint ubase=uint(world)*uint(max(nu,1));
  int bo=world*nbody, jo=world*max(njnt,1), so=world*max(nsite,1);
  int mstride = max(nv, 1);
  for (int a=0;a<nu;++a) {
    float len=0.0f;
    device float* mom = out_moment + (ubase + uint(a)) * uint(mstride);
    for (int d=0;d<mstride;++d) mom[d]=0.0f;
    int t=trntype[a];
    int id0=trnid[2*a], id1=trnid[2*a+1];
    float g0=gear[6*a], g1=gear[6*a+1], g2=gear[6*a+2];
    if (t==0 || t==1) {
      int j=id0;
      int jt=(j>=0&&j<njnt)?jnt_type[j]:-1;
      if (jt==2 || jt==3) {
        int qa=jnt_qposadr[j], da=jnt_dofadr[j];
        len=qpos[qbase+uint(qa)]*g0;
        if (da>=0&&da<nv) mom[da]=g0;
      } else if (jt==1) {
        int qa=jnt_qposadr[j], da=jnt_dofadr[j];
        float4 q=ak_qnorm(float4(qpos[qbase+uint(qa)],qpos[qbase+uint(qa)+1],qpos[qbase+uint(qa)+2],qpos[qbase+uint(qa)+3]));
        float3 axis=ak_quat2vel(q);
        float3 gax=float3(g0,g1,g2);
        if (t==1) gax=ak_qrot(ak_qconj(q),gax);
        len=dot(axis,gax);
        for (int k=0;k<3;++k) { int dof=da+k; if (dof>=0&&dof<nv) mom[dof]=k==0?gax.x:(k==1?gax.y:gax.z); }
      } else if (jt==0) {
        int qa=jnt_qposadr[j], da=jnt_dofadr[j];
        float4 q=float4(qpos[qbase+uint(qa)+3],qpos[qbase+uint(qa)+4],qpos[qbase+uint(qa)+5],qpos[qbase+uint(qa)+6]);
        q=ak_qnorm(q);
        float3 gax=ak_qrot(t==0?float4(1,0,0,0):ak_qconj(q),float3(gear[6*a+3],gear[6*a+4],gear[6*a+5]));
        len=0.0f;
        for (int k=0;k<3;++k) { int dof=da+k; if (dof>=0&&dof<nv) mom[dof]=k==0?g0:(k==1?g1:g2); }
        for (int k=0;k<3;++k) { int dof=da+3+k; if (dof>=0&&dof<nv) mom[dof]=k==0?gax.x:(k==1?gax.y:gax.z); }
      }
    } else if (t==3) {
      for (int q=0;q<nq;++q) len+=fixed_length_map[a*max(nq,1)+q]*qpos[qbase+uint(q)];
      for (int d=0;d<nv;++d) mom[d]=fixed_moment_map[a*mstride+d];
    } else if (t==2) {
      int crank=id0, slider=id1;
      float3 sp=float3(site_pos[(so+slider)*3],site_pos[(so+slider)*3+1],site_pos[(so+slider)*3+2]);
      float4 sq=float4(site_quat[(so+slider)*4],site_quat[(so+slider)*4+1],site_quat[(so+slider)*4+2],site_quat[(so+slider)*4+3]);
      float3x3 sm=ak_quat2mat(sq);
      // Metal matrices are column-major: source site_xmat[2,5,8]
      // is the world-space local Z column, not the third row.
      float3 axis=sm[2];
      float3 cp=float3(site_pos[(so+crank)*3],site_pos[(so+crank)*3+1],site_pos[(so+crank)*3+2]);
      float3 vec=cp-sp;
      float rod=cranklength[a];
      float av=dot(vec,axis);
      float det=av*av+rod*rod-dot(vec,vec);
      float sdet=0.0f;
      bool ok=det>0.0f;
      if (ok) { sdet=sqrt(det); len=av-sdet; } else { len=av; }
      int slider_body = (slider>=0&&slider<nsite)?site_bodyid[slider]:0;
      int crank_body = (crank>=0&&crank<nsite)?site_bodyid[crank]:0;
      float dlda[3], dldv[3];
      if (ok) {
        float k1=1.0f-av/sdet;
        dldv[0]=axis.x*k1+vec.x/sdet; dldv[1]=axis.y*k1+vec.y/sdet; dldv[2]=axis.z*k1+vec.z/sdet;
        // Pinned mj_transmission: d(length)/d(axis) = vec*(1-av/sdet).
        dlda[0]=vec.x*k1; dlda[1]=vec.y*k1; dlda[2]=vec.z*k1;
      } else {
        dlda[0]=vec.x; dlda[1]=vec.y; dlda[2]=vec.z;
        dldv[0]=axis.x; dldv[1]=axis.y; dldv[2]=axis.z;
      }
      for (int d=0;d<nv;++d) {
        float3 jpS, jrS, jpP, jrP;
        ak_point_jac_dof(sp, slider_body, d,
          body_pos,body_quat,joint_anchor,joint_axis,body_parentid,body_jntadr,body_jntnum,
          jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jpS,&jrS);
        ak_point_jac_dof(cp, crank_body, d,
          body_pos,body_quat,joint_anchor,joint_axis,body_parentid,body_jntadr,body_jntnum,
          jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jpP,&jrP);
        float row=0.0f;
        float3 cx=cross(jrS,axis);
        for (int k=0;k<3;++k) {
          float jp = (k==0?(jpP.x-jpS.x):(k==1?(jpP.y-jpS.y):(jpP.z-jpS.z)));
          float axj = k==0?cx.x:(k==1?cx.y:cx.z);
          float dd0 = k==0?dlda[0]:(k==1?dlda[1]:dlda[2]);
          float dd1 = k==0?dldv[0]:(k==1?dldv[1]:dldv[2]);
          row += dd0*axj + dd1*jp;
        }
        mom[d]=row*g0;
      }
      len*=g0;
    } else if (t==4) {
      int sb=(id0>=0&&id0<nsite)?site_bodyid[id0]:0;
      float3 sp=float3(site_pos[(so+id0)*3],site_pos[(so+id0)*3+1],site_pos[(so+id0)*3+2]);
      float4 sq=float4(site_quat[(so+id0)*4],site_quat[(so+id0)*4+1],site_quat[(so+id0)*4+2],site_quat[(so+id0)*4+3]);
      if (id1==-1) {
        float3x3 sm=ak_quat2mat(sq);
        float3 wt=sm*float3(g0,g1,g2);
        float3 wr=sm*float3(gear[6*a+3],gear[6*a+4],gear[6*a+5]);
        len=0.0f;
        for (int d=0;d<nv;++d) {
          float3 jp, jr;
          ak_point_jac_dof(sp,sb,d,body_pos,body_quat,joint_anchor,joint_axis,body_parentid,
            body_jntadr,body_jntnum,jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jp,&jr);
          mom[d]=jp.x*wt.x+jp.y*wt.y+jp.z*wt.z
                +jr.x*wr.x+jr.y*wr.y+jr.z*wr.z;
        }
      } else {
        int rsb=(id1>=0&&id1<nsite)?site_bodyid[id1]:0;
        float3 rp=float3(site_pos[(so+id1)*3],site_pos[(so+id1)*3+1],site_pos[(so+id1)*3+2]);
        float4 rq=float4(site_quat[(so+id1)*4],site_quat[(so+id1)*4+1],site_quat[(so+id1)*4+2],site_quat[(so+id1)*4+3]);
        int b0=(sb>=0&&sb<nbody)?body_weldid[sb]:0;
        int b1=(rsb>=0&&rsb<nbody)?body_weldid[rsb]:0;
        int da0=(b0>=0&&b0<nbody)?(body_dofadr[b0]+body_dofnum[b0]-1):-1;
        int da1=(b1>=0&&b1<nbody)?(body_dofadr[b1]+body_dofnum[b1]-1):-1;
        int common=-1;
        if (da0>=0&&da1>=0) {
          int x0=da0,x1=da1,guard=0;
          int max_guard = mstride * 2 + 4;
          while (x0!=x1&&guard<max_guard) {
            if (x0<x1) x1=(x1>=0&&x1<nv)?dof_parentid[x1]:-1; else x0=(x0>=0&&x0<nv)?dof_parentid[x0]:-1;
            if (x0==-1||x1==-1) break;
            guard++;
          }
          if (x0==x1) common=x0;
        }
        len=0.0f;
        for (int d=0;d<nv;++d) mom[d]=0.0f;
        bool has_t = (g0!=0.0f||g1!=0.0f||g2!=0.0f);
        bool has_r = (gear[6*a+3]!=0.0f||gear[6*a+4]!=0.0f||gear[6*a+5]!=0.0f);
        if (has_t) {
          float3 vec=sp-rp;
          float3x3 rm=ak_quat2mat(rq);
          float3 vloc=transpose(rm)*vec;
          len+=dot(vloc,float3(g0,g1,g2));
          float3 wt=rm*float3(g0,g1,g2);
          for (int d=0;d<nv;++d) {
            if (ak_is_common_ancestor_dof(d, common, nv, dof_parentid)) continue;
            float3 jp, jr, jp0, jr0;
            ak_point_jac_dof(sp,sb,d,body_pos,body_quat,joint_anchor,joint_axis,body_parentid,
              body_jntadr,body_jntnum,jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jp,&jr);
            ak_point_jac_dof(rp,rsb,d,body_pos,body_quat,joint_anchor,joint_axis,body_parentid,
              body_jntadr,body_jntnum,jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jp0,&jr0);
            float3 diff = jp - jp0;
            mom[d]+=diff.x*wt.x+diff.y*wt.y+diff.z*wt.z;
          }
        }
        if (has_r) {
          float4 q0=float4(site_quat[(so+id0)*4],site_quat[(so+id0)*4+1],site_quat[(so+id0)*4+2],site_quat[(so+id0)*4+3]);
          // The pinned rotational length constructs local_site_quat *
          // body_xquat, whereas FK exposes body_xquat * local_site_quat.
          // Recover the local quaternion from FK without a host pose readback.
          float4 bq0=float4(body_quat[(bo+sb)*4],body_quat[(bo+sb)*4+1],
                           body_quat[(bo+sb)*4+2],body_quat[(bo+sb)*4+3]);
          float4 bqr=float4(body_quat[(bo+rsb)*4],body_quat[(bo+rsb)*4+1],
                           body_quat[(bo+rsb)*4+2],body_quat[(bo+rsb)*4+3]);
          float4 source_q=ak_qmul(ak_qmul(ak_qconj(bq0),q0),bq0);
          float4 source_ref=ak_qmul(ak_qmul(ak_qconj(bqr),rq),bqr);
          float3 vec=ak_quat2vel(ak_qmul(ak_qconj(source_ref),source_q));
          len+=dot(vec,float3(gear[6*a+3],gear[6*a+4],gear[6*a+5]));
          float3x3 rm=ak_quat2mat(rq);
          float3 wr=rm*float3(gear[6*a+3],gear[6*a+4],gear[6*a+5]);
          for (int d=0;d<nv;++d) {
            if (ak_is_common_ancestor_dof(d, common, nv, dof_parentid)) continue;
            float3 jp, jr, jp0, jr0;
            ak_point_jac_dof(sp,sb,d,body_pos,body_quat,joint_anchor,joint_axis,body_parentid,
              body_jntadr,body_jntnum,jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jp,&jr);
            ak_point_jac_dof(rp,rsb,d,body_pos,body_quat,joint_anchor,joint_axis,body_parentid,
              body_jntadr,body_jntnum,jnt_type,jnt_dofadr,nbody,njnt,nv,bo,jo,&jp0,&jr0);
            float3 diff = jr - jr0;
            mom[d]+=diff.x*wr.x+diff.y*wr.y+diff.z*wr.z;
          }
        }
      }
    }
    float vel=0.0f;
    for (int d=0;d<nv;++d) vel+=mom[d]*qvel[vbase+uint(d)];
    out_length[ubase+uint(a)]=len;
    out_velocity[ubase+uint(a)]=vel;
  }
}

// Refresh velocity from cached transmission moments without evaluating any
// inactive world's generalized velocity or moment rows during masked stages.
kernel void general_actuator_velocity_from_moment(
    device const float* qvel [[buffer(0)]],
    device const float* moment [[buffer(1)]],
    constant int* dims [[buffer(2)]],
    device float* velocity [[buffer(3)]],
    uint world [[thread_position_in_grid]]) {
  int nv=dims[0], nu=dims[1], batch=dims[2];
  if (int(world)>=batch || dims[3+int(world)]==0) return;
  for (int actuator=0; actuator<nu; ++actuator) {
    float value=0.0f;
    for (int dof=0; dof<nv; ++dof)
      value += moment[(int(world)*nu+actuator)*max(nv,1)+dof]
          * qvel[int(world)*nv+dof];
    velocity[int(world)*nu+actuator]=value;
  }
}

// BODY-transmission adhesion moments from same-step candidate contacts.
// Pinned source: engine/engine_core_smooth.c mj_transmission (mjTRN_BODY).
// Averages contact normal Jacobian rows over candidate contacts involving the
// body and negates. The normal row is the stored translational normal
// projection (moment arms included); stored angular rows serve torsional
// friction, not force balance. Pinned pyramid-edge averaging reduces to the
// normal row by +/- symmetry. Gap candidates are included like the pinned
// exclude==1 path. Candidate buffers must be zeroed before generation so
// unwritten slots read exact zero (their frame normal is degenerate).
inline float transmission_contact_jacobian_get(
    device const float* storage, int world, int row, int dof,
    int nv, int sparse_mode) {
  if (!sparse_mode) {
    // Dense contact rows are laid out [world, slot, axis, dof]; the caller
    // computes that offset directly in the legacy branch below.
    return 0.0f;
  }
  device const int* first = reinterpret_cast<device const int*>(storage);
  int first_stride = first[9];
  if (first_stride < 12 || first_stride > 0x7fffffff / max(world + 1, 1))
    return 0.0f;
  device const int* h = first + world * first_stride;
  // Each world owns a typed CSR record. Validate all offsets before using its
  // row pointers so a malformed record cannot redirect an adhesion read.
  int stride = h[9], nr = h[3], nnz = h[5];
  if (stride < 12 || h[0] != 0x4d4a4353 || h[1] != 1 || h[2] != 1
      || nr < 0 || h[4] != nv || nnz < 0 || row < 0 || row >= nr
      || dof < 0 || dof >= nv || h[6] < 12 || h[7] < h[6] + nr + 1
      || h[8] < h[7] + nnz || h[8] + nnz > stride) return 0.0f;
  device const int* rowptr = h + h[6];
  device const int* columns = h + h[7];
  int lo = rowptr[row], hi = rowptr[row + 1];
  if (lo < 0 || hi < lo || hi > nnz) return 0.0f;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (columns[mid] < 0 || columns[mid] >= nv) return 0.0f;
    if (columns[mid] < dof) lo = mid + 1;
    else hi = mid;
  }
  if (lo >= rowptr[row + 1] || columns[lo] != dof) return 0.0f;
  device const float* values = storage + world * stride + h[8];
  return values[lo];
}

kernel void body_adhesion_moment(
    device float* moment [[buffer(0)]],
    device const float* contact_frame [[buffer(1)]],
    device const float* contact_jacobian [[buffer(2)]],
    device const int* pair_geoms [[buffer(3)]],
    device const int* geom_bodyid [[buffer(4)]],
    device const int* pair_offset [[buffer(5)]],
    device const int* trntype [[buffer(6)]],
    device const int* trnid [[buffer(7)]],
    constant int* dims [[buffer(8)]],
    uint world [[thread_position_in_grid]]) {
  int nc=dims[0], npairs=dims[1], nv=dims[2], nu=dims[3], batch=dims[4];
  int sparse_j = dims[5];
  if (uint(world)>=uint(batch)) return;
  if (dims[6 + int(world)] == 0) return;
  if (dims[6 + int(world)] == 0) return;
  uint ubase=uint(world)*uint(max(nu,1));
  for (int a=0;a<nu;++a) {
    if (trntype[a]!=5) continue;
    int id=trnid[2*a];
    for (int d=0;d<nv;++d) {
      float normal_sum=0.0f;
      int counter=0;
      for (int s=0;s<nc;++s) {
        int p=-1;
        for (int q=0;q<npairs;++q) {
          if (s>=pair_offset[q]&&s<pair_offset[q+1]) { p=q; break; }
        }
        if (p<0) continue;
        int ba=geom_bodyid[pair_geoms[2*p]], bb=geom_bodyid[pair_geoms[2*p+1]];
        if (ba!=id&&bb!=id) continue;
        uint fb=(uint(world)*uint(max(nc,1))+uint(s))*12u;
        float3 n=float3(contact_frame[fb],contact_frame[fb+1],contact_frame[fb+2]);
        if (dot(n,n)<1e-20f) continue;
        float normal_j;
        if (sparse_j) {
          int slot_rows_base=npairs+1;
          int canonical_row=pair_offset[slot_rows_base+s];
          normal_j=transmission_contact_jacobian_get(
              contact_jacobian,int(world),canonical_row,d,nv,sparse_j);
        } else {
          uint jb=(uint(world)*uint(max(nc,1))+uint(s))*uint(6*max(nv,1));
          normal_j=contact_jacobian[jb+uint(d)];
        }
        normal_sum+=normal_j;
        counter++;
      }
      if (counter>0)
        moment[(ubase+uint(a))*uint(max(nv,1))+uint(d)]
            += -normal_sum/float(counter);
    }
  }
}
