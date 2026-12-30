/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Resolve the recorded dependency DAG in submission order. For each render
 * the TA and FRAG vertices have distinct incoming edges. A compute vertex
 * can wait on a TA prefix independently of its full-render prefix. A prefix
 * is a set of predecessors, not a dependency between its members.
 *
 * A cut denotes a stream in this occurrence. A prior mask denotes vertices
 * before the command buffer. A tail is an edge without a destination yet.
 * The recording pass compiles barriers and events into these three forms.
 * Joins are componentwise maximum. No implicit edge joins adjacent packets.
 */
#include "hk_sync_dag.h"
#include "drm-uapi/asahi_drm.h"
#include "util/bitscan.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_drm_prior_core.h"
#include "hk_queue.h"

/* The latest render up to the ordinal cap that wrote memory, or 0 if none may
 * still run. The queue remembers its latest renders, in order. An older one may
 * have written memory: the wait then goes up to the last one it forgot, or to
 * cap if that is earlier. */
static uint64_t
latest_memory_writer(const struct hk_sync_queue *q, uint64_t cap)
{
   const uint64_t retired = q->retired_ord[HK_SYNC_VDM];
   const uint32_t n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (uint32_t i = 1; i <= n; ++i) {
      const uint32_t slot =
         (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - i) %
         HK_SYNC_RECENT_VDM_ATT;
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[slot];
      /* A copy fused into the render before it left an empty entry
       * (hk_sync_strip_fused_copy_vdms()). Older renders may still run. */
      if (!e->ordinal)
         continue;
      if (e->ordinal <= retired)
         return 0;
      if (e->ordinal <= cap && e->writes_memory)
         return e->ordinal;
   }
   const uint64_t forgotten = MIN2(cap, q->recent_vdm_att_evicted);
   return forgotten > retired ? forgotten : 0;
}

/* The part of a chain that a dependency narrowed to memory writers takes over:
 * of what transfer work waits for with HK_SYNC_XFER_MEM in prior
 * (sync_barrier_with_dep_bloom()), and of what the compute stages wait for with
 * HK_SYNC_CHAIN_COMPUTE_MEM (hk_sync_vertex_prior()). It goes up to the latest
 * render in the chain that wrote memory, as memory_cut() does within a command
 * buffer. Waits are prefixes, so it covers every such render in the chain. */
static inline uint64_t
chain_writers(const struct hk_sync_queue *q,
              const uint64_t tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
              const uint64_t last[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
              uint64_t tail_cdm_vdm_ta, uint16_t prior, unsigned sq)
{
   if (likely(!(prior & (HK_SYNC_XFER_MEM | HK_SYNC_CHAIN_COMPUTE_MEM))) ||
       sq != HK_SYNC_VDM)
      return 0;
   uint64_t chain = 0;
   if (prior & HK_SYNC_XFER_MEM)
      chain = tail[util_logbase2(HK_SYNC_XFER)][sq];
   if (prior & HK_SYNC_CHAIN_COMPUTE_MEM) {
      chain = MAX3(chain, tail[util_logbase2(HK_SYNC_COMPUTE)][sq],
                   tail[util_logbase2(HK_SYNC_CHAIN_COMPUTE)][sq]);
      chain = MAX2(chain, tail_cdm_vdm_ta);
   }
   if (!chain)
      return 0;
   /* The latest of all is not in the chain if it came after its end. */
   const uint64_t writer = last[util_logbase2(HK_SYNC_GFX_MEM)][sq];
   if (!q->exact_prior)
      return MIN2(chain, writer);
   return writer <= chain ? writer : latest_memory_writer(q, chain);
}

static uint64_t
vdm_att_ring_latest(const struct hk_sync_queue *q, uint64_t cap, uint64_t bloom,
                    uint64_t base_floor)
{
   uint64_t v = base_floor;
   if (cap <= v || !bloom)
      return v;
   if (q->recent_vdm_att_evicted)
      v = MAX2(v, MIN2(cap, q->recent_vdm_att_evicted));
   const uint32_t n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (uint32_t j = 0; j < n; ++j) {
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[j];
      if (e->ordinal > v && e->ordinal <= cap &&
          ((e->att_bloom | e->read_img_bloom) & bloom))
         v = e->ordinal;
   }
   return v;
}

/* The images a stream writes, for a wait on earlier command buffers that
 * image barriers narrowed to the renders of their own images: UINT64_MAX if it
 * may write any memory. */
static inline uint64_t
stream_write_bloom(const struct hk_cs *cs, uint16_t kind)
{
   return cs->sync.att_bloom && !cs->sync.vtx_exec && !(kind & HK_SYNC_GFX_MEM)
             ? cs->sync.att_bloom
             : UINT64_MAX;
}

/* The images for which a command buffer makes vertex shaders wait for compute
 * work: those its barriers name, or UINT64_MAX if one names none. A barrier
 * that continues a chain from earlier command buffers makes what the chain
 * leads to visible to vertex shaders through its own images alone, so it adds
 * no others, as within a command buffer (hk_sync_vertex_images_bloom()). The
 * fragment half, and vertex work that writes memory, wait through
 * HK_SYNC_GFX_FRAG for the whole chain. */
uint64_t
hk_sync_carried_cdm_img_bloom(const struct hk_cmd_buffer *cmd)
{
   const struct hk_sync_state *st = &cmd->sync;
   const struct hk_sync_dep *req =
      &st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM];
   uint64_t bloom = 0;
   if (req->cut || req->prior)
      bloom = st->cdm_img_bloom ?: UINT64_MAX;
   if (st->cdm_ro_img_barrier_vtx_count)
      bloom |= st->cdm_ro_img_barrier_vtx_bloom ?: UINT64_MAX;
   return bloom ?: UINT64_MAX;
}

static inline bool
cdm_stream_ta_demote_eligible(const struct hk_cs *cs, uint16_t kind,
                              bool alias_mem_stale, bool alias_att_bloom_stale,
                              bool linear_alias_live)
{
   return cs && cs->type == HK_CS_CDM && (kind & HK_SYNC_COMPUTE) != 0 &&
          (kind &
           ~(HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM | HK_SYNC_GFX_INDIRECT)) == 0 &&
          /* A missing launch record (meta, indirect helper, RT) is not
           * evidence of a buffer-only dispatch. */
          !hk_cs_uses_rt(cs) &&
          cs->sync.cdm_img_access_cmds == cs->stats.cmds &&
          !cs->sync.cdm_img_access_bloom && !cs->sync.reads_images &&
          !cs->sync.writes_images && !cs->sync.brl_transition &&
          !cs->sync.heap_reset_only && !hk_sync_heap_slots(&cs->sync) &&
          !cs->render_pack_compute_internal && !cs->imm_writes.size &&
          !cs->query_access && !cs->query_access_untracked &&
          !cs->query_access_ranges.size && !cs->imm_write_query_ranges.size &&
          !cs->imm_write_query_untracked && !cs->g17p_timestamp_query &&
          !cs->has_host_flush && !cs->query_reset_pending &&
          !cs->host_qcopies.size && !cs->oq_pending_count &&
          !cs->oq_stamps.size && !cs->timestamp.start.handle &&
          !cs->timestamp.end.handle && !cs->timestamp.vtx_end.handle &&
          hk_cs_end_alias_count(cs) == 0 && !alias_mem_stale &&
          !alias_att_bloom_stale && !linear_alias_live;
}

/* Recording ends at a command-buffer boundary. In particular a cut pointer
 * is never dereferenced in a later submit. Simultaneous use gets a private
 * result array, indexed by occurrence, even for repeated secondary buffers. */
static uint64_t
position(const struct hk_sync_dag *d, unsigned sq, const struct hk_cs *cs)
{
   if (!cs)
      return 0;
   const struct hk_sync_resolved *r =
      d->resolved ? &d->resolved[cs->sync.submit_slot] : &cs->sync.resolved;
   return r->index ? d->base[sq] + r->index : 0;
}

static void
encode(const struct hk_sync_dag *d, unsigned sq, uint64_t value,
       uint16_t *barrier, uint64_t *prior)
{
   *barrier = DRM_ASAHI_BARRIER_NONE;
   *prior = 0;
   if (!value)
      return;
   if (!d->q->exact_prior) {
      /* Legacy ordinal one represents every earlier ioctl. */
      *barrier = value - 1;
   } else if (value > d->base[sq] &&
              value - d->base[sq] < DRM_ASAHI_BARRIER_NONE) {
      *barrier = value - d->base[sq];
   } else {
      *prior = value;
   }
}

void
hk_sync_dag_init(struct hk_sync_dag *d, const struct hk_sync_queue *q,
                 bool flush)
{
   memset(d, 0, sizeof(*d));
   d->q = q;
   if (q->exact_prior) {
      memcpy(d->base, q->submitted, sizeof(d->base));
      memcpy(d->last, q->last_absolute, sizeof(d->last));
      memcpy(d->tail, q->tail, sizeof(d->tail));
      memcpy(d->heap, q->last_heap_slot, sizeof(d->heap));
      memcpy(d->indirect, q->tail_vtx_indirect, sizeof(d->indirect));
      memcpy(d->linear, q->tail_buf_mem_linear_img, sizeof(d->linear));
      d->compute_ta = q->tail_cdm_vdm_ta;
      d->cdm_images = q->tail_cdm_img_bloom;
   } else {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         d->base[sq] = 1;
         u_foreach_bit(k, q->ever[sq])
            d->last[k][sq] = 1;
         u_foreach_bit(hs, q->heap_slot_ever[sq])
            d->heap[hs][sq] = 1;
      }
   }

   if (flush) {
      d->count[HK_SYNC_CDM] = 1;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k)
         d->last[k][HK_SYNC_CDM] = d->base[HK_SYNC_CDM] + 1;
   }
}

void
hk_sync_dag_commit(const struct hk_sync_dag *d, struct hk_sync_queue *q)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      q->heap_slot_ever[sq] |= d->heap_mask[sq];
   if (!q->exact_prior)
      return;

   memcpy(q->last_absolute, d->last, sizeof(d->last));
   memcpy(q->tail, d->tail, sizeof(d->tail));
   memcpy(q->last_heap_slot, d->heap, sizeof(d->heap));
   memcpy(q->tail_vtx_indirect, d->indirect, sizeof(d->indirect));
   memcpy(q->tail_buf_mem_linear_img, d->linear, sizeof(d->linear));
   q->tail_cdm_vdm_ta = d->compute_ta;
   q->tail_cdm_img_bloom = d->cdm_images;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      q->submitted[sq] += d->count[sq];
}

/* The cut dominates every pre-CB producer if present. The image filter
 * belongs to a particular recorded dependency, never to an execution-only
 * edge. Unknown, aliased and evicted entries retain the required prefix. */
static uint64_t
producer(const struct hk_sync_dag *d, unsigned sq, struct hk_sync_dep dep)
{
   uint64_t v = position(d, sq, dep.cut);
   if (v)
      return v;
   const uint64_t images = dep.rpack_vdm_img_bloom;
   u_foreach_bit(k, dep.prior) {
      const uint64_t last = d->last[k][sq];
      if (last <= v)
         continue;
      if (sq == HK_SYNC_VDM && BITFIELD_BIT(k) == HK_SYNC_GFX && images &&
          images != UINT64_MAX && !d->stale_images && d->q->exact_prior)
         v = vdm_att_ring_latest(d->q, last, images, v);
      else
         v = last;
   }
   return v;
}

static uint64_t
inherited(const struct hk_sync_dag *d, unsigned sq, uint16_t prior,
          uint16_t classes, bool include_ta)
{
   const uint64_t ta = include_ta ? d->compute_ta : 0;
   uint64_t v = chain_writers(d->q, d->tail, d->last, ta, prior, sq);
   u_foreach_bit(k, classes)
      v = MAX2(v, d->tail[k][sq]);
   if (sq == HK_SYNC_VDM && (classes & HK_SYNC_COMPUTE))
      v = MAX2(v, ta);
   return v;
}

static uint64_t
tail_edge(const struct hk_sync_dag *d, unsigned sq, struct hk_sync_dep dep,
          bool include_ta)
{
   return MAX2(
      producer(d, sq, dep),
      inherited(d, sq, dep.prior, hk_sync_chain_kinds(dep.prior), include_ta));
}

/* Recording and submission must agree about deferred requirements. The
 * summary is only an accelerator. A packed or synthetic CB may lack it. */
void
hk_sync_dag_summarize(const struct hk_cmd_buffer *cmd,
                      struct hk_cmd_submit_summary *summary)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      uint16_t req_mask = 0, last_mask = 0;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         const struct hk_sync_dep edge =
            hk_sync_carried_requirement(cmd, k, sq);
         if (edge.cut || edge.prior)
            req_mask |= BITFIELD_BIT(k);
         if (cmd->sync.last[k][sq])
            last_mask |= BITFIELD_BIT(k);
      }
      summary->req_mask[sq] = req_mask;
      summary->last_mask[sq] = last_mask;
   }
}

void
hk_sync_dag_boundary(struct hk_sync_dag *d, const struct hk_cmd_buffer *cmd)
{
   /* All outgoing edges observe the SAME incoming frontier. In-place ORs
    * would incorrectly chain two independent barriers in the same CB. */
   const bool summary = cmd->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID;
   hk_sync_frontier next;
   memcpy(next, d->tail, sizeof(next));
   const unsigned compute = util_logbase2(HK_SYNC_COMPUTE);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint16_t req_mask = summary ? cmd->submit_summary.req_mask[sq]
                                        : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
      u_foreach_bit(k, req_mask) {
         struct hk_sync_dep req = hk_sync_carried_requirement(cmd, k, sq);
         if (!req.cut && !req.prior)
            continue;
         if (BITFIELD_BIT(k) == HK_SYNC_GFX_FRAG)
            req.rpack_vdm_img_bloom = UINT64_MAX;
         const uint64_t v = tail_edge(d, sq, req, k != compute);
         if (sq == HK_SYNC_CDM && BITFIELD_BIT(k) == HK_SYNC_GFX_IMG && v) {
            const uint64_t bloom =
               d->stale_images ? UINT64_MAX : hk_sync_carried_cdm_img_bloom(cmd);
            d->cdm_images = d->tail[k][sq] ? d->cdm_images | bloom : bloom;
         }
         next[k][sq] = MAX2(next[k][sq], v);
      }
      struct hk_sync_dep req = hk_sync_carried_indirect(cmd, sq);
      if (req.cut || req.prior)
         d->indirect[sq] = MAX2(d->indirect[sq], tail_edge(d, sq, req, true));
      if (cmd->sync.buf_barrier_skipped_gfx_img) {
         req = hk_sync_carried_requirement(
            cmd, util_logbase2(HK_SYNC_GFX_VTX_MEM), sq);
         d->linear[sq] = MAX2(d->linear[sq], tail_edge(d, sq, req, true));
      }
   }

   /* Only the direct producer of a TA -> compute edge is TA-only.
    * Dependencies that reached it through other stages retain their scope. */
   const struct hk_sync_dep ta = cmd->sync.req_cdm_vdm_ta;
   if (ta.cut || ta.prior) {
      const uint64_t direct = producer(d, HK_SYNC_VDM, ta);
      const uint64_t chain = inherited(d, HK_SYNC_VDM, ta.prior,
                                       hk_sync_chain_kinds(ta.prior), false);
      d->compute_ta = MAX2(d->compute_ta, direct);
      next[compute][HK_SYNC_VDM] = MAX2(next[compute][HK_SYNC_VDM], chain);
      if (!d->q->exact_prior)
         next[compute][HK_SYNC_VDM] = MAX2(next[compute][HK_SYNC_VDM], direct);
   }
   memcpy(d->tail, next, sizeof(next));

   if (list_is_empty(&cmd->control_streams))
      return;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint16_t mask = summary ? cmd->submit_summary.last_mask[sq]
                                    : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
      u_foreach_bit(k, mask) {
         const uint64_t value = position(d, sq, cmd->sync.last[k][sq]);
         d->last[k][sq] = MAX2(d->last[k][sq], value);
      }
   }
}

/* History entries are tagged with absolute ordinals. A remap, an eviction,
 * or a gap (such as an injected host flush) can only disable a proof. */
static const struct hk_sync_vdm_att *
render_at(const struct hk_sync_queue *q, uint64_t ord)
{
   if (ord <= q->recent_vdm_att_evicted)
      return NULL;
   const unsigned n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (unsigned i = 1; i <= n; ++i) {
      const unsigned j = (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - i) %
                         HK_SYNC_RECENT_VDM_ATT;
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[j];
      if (e->ordinal == ord)
         return e;
   }
   return NULL;
}

static bool
ta_excludes_render(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
                   const struct hk_sync_vdm_att *e)
{
   if (e->writes_memory || d->stale_images || d->stale_memory)
      return false;
   if (!s->vtx_images)
      return true;
   if (!s->vtx_img_unsafe && s->vtx_img_bloom &&
       !(e->att_bloom & s->vtx_img_bloom))
      return true;
   if (s->vtx_img_unsafe && hk_sync_stream_excl_ok(s) && e->atts_exact &&
       hk_sync_atts_covered_by(&e->written_atts, &s->excl_atts))
      return true;
   return !d->type_alias && hk_sync_stream_dim_ok(s) && e->att_img_dims &&
          !(e->att_img_dims & s->vtx_img_dims);
}

static uint64_t
ta_render_images(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
                 uint64_t required)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_dep images = {.prior = s->dep_ta_img_prior};
   const uint64_t cap =
      MAX2(d->tail[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM],
           tail_edge(d, HK_SYNC_VDM, images, true));
   if (cap <= required || (!s->vtx_img_unsafe && !s->vtx_img_bloom))
      return required;
   required = MAX2(required, MIN2(cap, q->recent_vdm_att_evicted));
   const unsigned n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (unsigned i = 0; i < n; ++i) {
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[i];
      if (e->ordinal > required && e->ordinal <= cap &&
          !ta_excludes_render(d, s, e))
         required = e->ordinal;
   }
   return required;
}

static const struct hk_sync_cdm_rec *
compute_at(const struct hk_sync_dag *d, uint64_t ord)
{
   if (ord > d->cdm_start) {
      const struct hk_sync_cdm_rec *e = &d->local_cdm[ord % HK_SYNC_RECENT_CDM];
      return e->ordinal == ord ? e : NULL;
   }
   const struct hk_sync_queue *q = d->q;
   if (ord <= q->recent_cdm_evicted)
      return NULL;
   const unsigned n = MIN2(q->recent_cdm_count, HK_SYNC_RECENT_CDM);
   for (unsigned i = 0; i < n; ++i) {
      if (q->recent_cdm[i].ordinal == ord)
         return &q->recent_cdm[i];
   }
   return NULL;
}

/* A suffix of pure storage-image producers may be invisible to TA. Check
 * the dependencies they carry too, including a possible WAR with a render
 * that only read data. Never apply this to general compute or queries. */
static uint64_t
ta_compute_images(const struct hk_sync_dag *d, const struct hk_cs *cs,
                  uint64_t c, uint64_t v)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_stream *s = &cs->sync;
   const bool use_dim = !d->type_alias && hk_sync_stream_dim_ok(s);
   const bool use_bloom =
      !d->stale_images && !s->vtx_img_unsafe && s->vtx_img_bloom != 0;
   if (!q->exact_prior || s->brl_transition || s->vtx_exec ||
       cs->gen1_native_vertex_rq ||
       cs->timestamp.start.handle || cs->timestamp.vtx_end.handle ||
       cs->query_access || cs->g17p_timestamp_query || d->linear_alias ||
       d->stale_images || d->stale_memory ||
       (s->vtx_images && !use_dim && !use_bloom))
      return c;

   const uint64_t floor =
      MAX2(q->wait_floor[HK_SYNC_CDM], q->retired_ord[HK_SYNC_CDM]);
   uint64_t covered = MAX2(v, q->retired_ord[HK_SYNC_VDM]);
   while (c > floor) {
      const struct hk_sync_cdm_rec *e = compute_at(d, c);
      if (!e || !e->pure_opt_img || !e->write_img_dims)
         break;
      uint8_t dims = e->write_img_dims;
      if (d->compat_3d && (dims & (HK_IMG_DIM_2D | HK_IMG_DIM_3D)))
         dims |= HK_IMG_DIM_2D | HK_IMG_DIM_3D;
      const uint64_t rec_write_bloom =
         (e->write_img_alias_gen == d->cur_alias_gen &&
          e->write_img_bloom != 0)
            ? e->write_img_bloom
            : UINT64_MAX;
      if (s->vtx_images) {
         const bool skip_dim = use_dim && !(s->vtx_img_dims & dims);
         const bool skip_bloom =
            use_bloom && rec_write_bloom != UINT64_MAX &&
            !(rec_write_bloom & s->vtx_img_bloom);
         if (!skip_dim && !skip_bloom)
            break;
      }
      for (uint64_t r = e->vdm_wait; r > covered; --r) {
         const struct hk_sync_vdm_att *att = render_at(q, r);
         if (!att || !ta_excludes_render(d, s, att))
            return c;
      }
      covered = MAX2(covered, e->vdm_wait);
      --c;
   }
   return c;
}

/* Repair references invalidated by stream folding or an alias generation
 * change. No live stream may depend on itself or a future command. */
static struct hk_sync_dep
recorded_edge(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
              const struct hk_cs *cs, unsigned sq, uint16_t kind, bool ta)
{
   const struct hk_sync_stream *s = &cs->sync;
   struct hk_sync_dep edge = ta ? s->dep_ta[sq] : s->dep[sq];
   if (sq == HK_SYNC_VDM) {
      if ((d->stale_memory || d->stale_images) &&
          (!ta || !d->q->load_hazard_frag ||
           (d->stale_images && s->vtx_images)))
         edge.cut = hk_sync_later(edge.cut, s->att_barrier_fallback);
      if (ta && (d->type_alias || d->stale_images))
         edge.cut = hk_sync_later(edge.cut, s->vtx_dim_vdm_fallback);
      if (edge.rpack_vdm_img_bloom) {
         if (d->stale_images || s->vtx_exec)
            edge.rpack_vdm_img_bloom = UINT64_MAX;
         else if (!ta)
            edge.rpack_vdm_img_bloom |= stream_write_bloom(cs, kind);
      }
   }
   if (sq == HK_SYNC_CDM && d->stale_images && (!ta || s->vtx_images) &&
       (s->cdm_ro_fallback.cut || s->cdm_ro_fallback.prior)) {
      if (s->cdm_ro_fallback.cut)
         edge.cut = hk_sync_later(edge.cut, s->cdm_ro_fallback.cut);
      if (s->cdm_ro_fallback.prior)
         hk_sync_dep_merge_prior(&edge, s->cdm_ro_fallback.prior,
                                 s->cdm_ro_fallback.rpack_vdm_img_bloom);
   }
   if ((edge.cut && (edge.cut == cs || hk_sync_before(cs, edge.cut))) ||
       (d->stale_images && s->skip_fallback[sq] && (!ta || s->vtx_images)))
      edge.cut = hk_sync_latest_before(cmd, sq, cs);
   return edge;
}

static uint64_t
wait_for(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
         unsigned sq, struct hk_sync_dep edge, uint16_t classes,
         bool include_ta)
{
   if (!s->brl_transition)
      classes |= hk_sync_chain_kinds(edge.prior);
   uint64_t v = producer(d, sq, edge);
   /* Even when a direct TA -> compute dependency is sent separately, a
    * writer reached through a memory chain must remain a full dependency. */
   v = MAX2(v, inherited(d, sq, edge.prior, classes, include_ta));
   if (!include_ta && (edge.prior & HK_SYNC_CHAIN_COMPUTE_MEM))
      v = MAX2(v, chain_writers(d->q, d->tail, d->last, d->compute_ta,
                                edge.prior, sq));
   if (d->q->exact_prior) {
      v = MAX2(v, d->q->wait_floor[sq]);
      if (s->brl_transition)
         v = MAX2(v, d->q->sem_wait_floor[sq]);
   }
   return v;
}

/* A compute node with a TA producer may still need an older FRAG producer.
 * Only an exact, non-aliased render with no fragment shader, side effects or
 * query operations can shorten that second prefix. A shader that reads no
 * images can still overwrite a buffer a fragment shader reads (WAR). */
static void
compute_edges(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
              const struct hk_cs *cs, uint16_t kind, uint16_t carry,
              uint64_t *frag, uint64_t *ta)
{
   const struct hk_sync_stream *s = &cs->sync;
   const struct hk_sync_queue *q = d->q;
   const bool compute = (kind & HK_SYNC_COMPUTE) &&
                        !(kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)) &&
                        !s->brl_transition && !s->heap_reset_only;
   struct hk_sync_dep t = s->dep_cdm_vdm_ta;
   if (t.cut && (t.cut == cs || hk_sync_before(cs, t.cut)))
      t.cut = hk_sync_latest_before(cmd, HK_SYNC_VDM, cs);

   const uint64_t direct = producer(d, HK_SYNC_VDM, t);
   const uint64_t chain = inherited(d, HK_SYNC_VDM, t.prior,
                                    hk_sync_chain_kinds(t.prior), !compute);
   *frag = MAX2(*frag, chain);
   if (!compute || !q->compute_ta_barriers || !q->exact_prior || q->serialize) {
      *frag = MAX2(*frag, direct);
      if (compute || (carry & HK_SYNC_COMPUTE))
         *frag = MAX2(*frag, d->compute_ta);
      *ta = *frag;
      return;
   }

   *ta = MAX3(*frag, direct, d->compute_ta);
   const uint64_t floor =
      MAX2(q->retired_ord[HK_SYNC_VDM], q->wait_floor[HK_SYNC_VDM]);
   if (*frag > floor &&
       cdm_stream_ta_demote_eligible(cs, kind, d->stale_memory, d->stale_images,
                                     d->linear_alias)) {
      while (*frag > floor) {
         const struct hk_sync_vdm_att *r = render_at(q, *frag);
         if (!r || !r->ta_demote_safe)
            break;
         --*frag;
      }
   }
}

static uint64_t
render_ta(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
          const struct hk_cs *cs, uint16_t kind, unsigned sq)
{
   const struct hk_sync_stream *s = &cs->sync;
   struct hk_sync_dep t = recorded_edge(d, cmd, cs, sq, kind, true);
   uint16_t classes = hk_sync_render_ta_kind(kind, hk_sync_image_class(cmd));
   classes |= hk_sync_stream_vtx_gates(s);
   if (s->vtx_exec)
      classes |= HK_SYNC_GFX_FRAG;
   const bool precise = d->q->exact_prior && !d->stale_images &&
                        !s->brl_transition && s->vtx_images;
   const bool filter_render =
      sq == HK_SYNC_VDM && precise &&
      (!s->vtx_img_unsafe || hk_sync_stream_excl_ok(s) ||
       (!d->type_alias && hk_sync_stream_dim_ok(s)));
   const bool filter_compute =
      sq == HK_SYNC_CDM && precise && !s->vtx_img_unsafe &&
      d->cdm_images != UINT64_MAX && !(d->cdm_images & s->vtx_img_bloom);
   if (!filter_render && !filter_compute) {
      if (sq == HK_SYNC_VDM)
         hk_sync_dep_merge_prior(&t, s->dep_ta_img_prior, UINT64_MAX);
      else
         t.prior |= s->dep_ta_cdm_img_prior;
      if (s->vtx_images)
         classes |= HK_SYNC_GFX_IMG;
   }
   if (s->brl_transition)
      classes = s->brl_carry;
   const uint64_t v = wait_for(d, s, sq, t, classes, true);
   return filter_render ? ta_render_images(d, s, v) : v;
}

void
hk_sync_dag_node(struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
                 struct hk_cs *cs, uint16_t kind, struct hk_sync_resolved *r)
{
   const struct hk_sync_stream *s = &cs->sync;
   const uint16_t carry = hk_sync_stream_carry(s, kind);
   const bool compute = cs->type == HK_CS_CDM;
   uint64_t full[HK_SYNC_NUM_SQ], ta[HK_SYNC_NUM_SQ];
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct hk_sync_dep edge = recorded_edge(d, cmd, cs, sq, kind, false);
      full[sq] = wait_for(d, s, sq, edge, carry, !compute);
      if (!compute) {
         ta[sq] = render_ta(d, cmd, cs, kind, sq);
      } else if (sq == HK_SYNC_VDM) {
         const uint16_t chain =
            s->brl_transition ? 0 : hk_sync_chain_kinds(edge.prior);
         compute_edges(d, cmd, cs, kind, carry | chain, &full[sq], &ta[sq]);
      } else {
         ta[sq] = full[sq];
      }
   }
   if (!compute)
      ta[HK_SYNC_CDM] =
         ta_compute_images(d, cs, ta[HK_SYNC_CDM], ta[HK_SYNC_VDM]);

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      uint64_t both = s->vtx_indirect ? d->indirect[sq] : 0;
      if (!compute && d->linear_alias && s->vtx_images) {
         if (cmd->sync.buf_barrier_skipped_gfx_img)
            both = MAX2(both, full[sq]);
         both = MAX2(both, d->linear[sq]);
      }
      if (!compute && d->stale_memory && sq == HK_SYNC_VDM)
         both = MAX2(both, full[sq]);
      u_foreach_bit(hs, hk_sync_heap_slots(s))
         both = MAX2(both, d->heap[hs][sq]);
      full[sq] = MAX2(full[sq], both);
      ta[sq] = MAX2(ta[sq], both);
      encode(d, sq, full[sq], &r->barrier[sq], &r->prior[sq]);
      encode(d, sq, ta[sq], &r->barrier_ta[sq], &r->prior_ta[sq]);
   }
   r->ta_split = false; /* Set after tile and first-command dependencies. */
   if (compute && r->index && d->q->exact_prior) {
      const uint64_t ord = d->base[HK_SYNC_CDM] + r->index;
      const bool pure =
         !d->stale_images && hk_sync_pure_image_compute(cs, kind);
      d->local_cdm[ord % HK_SYNC_RECENT_CDM] = (struct hk_sync_cdm_rec){
         .ordinal = ord,
         .vdm_wait = MAX2(full[HK_SYNC_VDM], ta[HK_SYNC_VDM]),
         .write_img_bloom =
            (pure && s->cdm_write_img_bloom) ? s->cdm_write_img_bloom
                                             : UINT64_MAX,
         .write_img_alias_gen = d->cur_alias_gen,
         .write_img_dims = pure ? s->cdm_write_img_dims : 0,
         .pure_opt_img = pure,
      };
   }
}

/* Only use a compute prefix as a witness for completed renders. A nonzero
 * compute dependency is also an input to channel selection and cross-pipe
 * stamp publication. A path through a render cannot replace that contract.
 * Record full render completion only, never a compute packet's TA-only wait. */
static uint64_t
covered(const struct hk_sync_dag_reduction *g, uint64_t through)
{
   unsigned i = g->newest;
   for (unsigned n = 0; n < HK_SYNC_DAG_HISTORY; ++n) {
      const struct hk_sync_dag_proof *p = &g->prefix[i];
      if (p->through <= through)
         return p->covers;
      i = (i + HK_SYNC_DAG_HISTORY - 1) % HK_SYNC_DAG_HISTORY;
   }
   return 0;
}

void
hk_sync_dag_reduce(struct hk_sync_queue *q,
                   const uint64_t base[HK_SYNC_NUM_SQ], const struct hk_cs *cs,
                   uint32_t index, struct hk_sync_resolved *r)
{
   if (hk_cs_uses_rt(cs))
      return;

   struct hk_sync_dag_reduction *g = &q->reduction;
   const unsigned v = HK_SYNC_VDM, c = HK_SYNC_CDM;
   const uint64_t render =
      hk_drm_render_prefix(base[v], r->barrier[v], r->prior[v]);
   if (!render)
      return;

   const uint64_t vertex = r->ta_split
      ? hk_drm_render_prefix(base[v], r->barrier_ta[v], r->prior_ta[v])
      : render;
   if (cs->type == HK_CS_VDM) {
      /* Keep the fragment ring's own prior, including for partial renders.
       * Only the actual tiling prefix can prove that its render dependency
       * is covered. A later compute wait at FRAG proves nothing about TA. */
      if (!q->load_hazard_frag || cs->m5_vertex_tps || !vertex)
         return;
      const uint64_t ta_compute =
         r->ta_split
            ? hk_drm_render_prefix(base[c], r->barrier_ta[c], r->prior_ta[c])
            : hk_drm_render_prefix(base[c], r->barrier[c], r->prior[c]);
      if (ta_compute && vertex <= covered(g, ta_compute)) {
         if (!r->ta_split) {
            r->barrier_ta[c] = r->barrier[c];
            r->prior_ta[c] = r->prior[c];
         }
         r->barrier_ta[v] = DRM_ASAHI_BARRIER_NONE;
         r->prior_ta[v] = 0;
         r->ta_split = true;
      }
      return;
   }

   const uint64_t compute =
      hk_drm_render_prefix(base[c], r->barrier[c], r->prior[c]);
   const uint64_t via = compute ? covered(g, compute) : 0;
   if (render <= via) {
      r->barrier[v] = DRM_ASAHI_BARRIER_NONE;
      r->prior[v] = 0;
      if (vertex <= via) {
         r->barrier_ta[v] = DRM_ASAHI_BARRIER_NONE;
         r->prior_ta[v] = 0;
         r->ta_split = false;
      }
   } else if (render > g->prefix[g->newest].covers) {
      const uint64_t through = base[c] + index;
      assert(through > g->prefix[g->newest].through);
      g->newest = (g->newest + 1) % HK_SYNC_DAG_HISTORY;
      g->prefix[g->newest] = (struct hk_sync_dag_proof){through, render};
   }
}
