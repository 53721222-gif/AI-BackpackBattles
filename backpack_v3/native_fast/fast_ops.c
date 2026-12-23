/* Zero-hardcoding native C11 hot-path accelerator for backpack_v3:
 * 1. fast_compile_board:      UniversalCatalogV3.compile_board (V5 surrogate graph + spatial)
 * 2. fast_build_step_tensors: SpatialPolicy build_step_tensors (V3/V4/V5 placement & LNS repair)
 * 3. fast_affinity_score:     FastAffinityPlacer.score_board_fast
 *
 * Strictly generic over item_idx, 63-bit board bitmasks, and runtime-uploaded catalog tables.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define BPB_API __declspec(dllexport)
#else
#define BPB_API __attribute__((visibility("default")))
#endif

#define ROWS 7
#define COLS 9
#define CELLS 63
#define N_STAR 5
#define C_SPATIAL_V5 20
#define D_NODE_META 36
#define D_EDGE_FEAT 16
#define C_POL_SPATIAL 18
#define D_POL_CAND 48

#define FULL_BOARD_MASK ((1ULL << 63) - 1ULL)

static const uint64_t NOT_LEFT_COL  = 0x7FBFF7FEFFDFBF7EULL; /* bits with col > 0 */
static const uint64_t NOT_RIGHT_COL = 0x3FDFFBFF7FEFFDFBULL; /* bits with col < 8 */
static const uint64_t NO_RIGHT1     = 0x3FDFFBFF7FEFFDFBULL; /* col < 8 */
static const uint64_t NO_RIGHT2     = 0x1FCFF9FF3FCFF9F9ULL; /* col < 7 */

/* Runtime mask verification in init so we never depend on manual hex constants */
static uint64_t G_NOT_LEFT = 0;
static uint64_t G_NOT_RIGHT = 0;
static uint64_t G_NO_RIGHT1 = 0;
static uint64_t G_NO_RIGHT2 = 0;

static inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}
static inline int ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

static inline uint64_t adj4_mask(uint64_t m) {
    uint64_t left  = (m & G_NOT_LEFT) >> 1;
    uint64_t right = (m & G_NOT_RIGHT) << 1;
    uint64_t up    = m >> COLS;
    uint64_t down  = (m << COLS) & FULL_BOARD_MASK;
    return (left | right | up | down) & ~m;
}

static inline int count_2x2(uint64_t m) {
    uint64_t h2 = m & G_NO_RIGHT1 & (m >> 1);
    return popcnt64(h2 & (h2 >> COLS));
}

static inline int count_3line(uint64_t m) {
    uint64_t h3 = m & G_NO_RIGHT2 & (m >> 1) & (m >> 2);
    uint64_t v3 = m & (m >> COLS) & (m >> (2 * COLS));
    return popcnt64(h3) + popcnt64(v3);
}

/* ==================== Static Catalog Storage ==================== */
typedef struct {
    int n_items;
    int32_t *is_bag;
    int32_t *n_cells;
    int32_t *sockets;
    int32_t *star_counts;   /* [n_items * 5] */
    int32_t *star_sum;      /* [n_items] */
    uint64_t *types_mask;
    uint64_t *gained_stacks;
    uint64_t *used_stacks;
    uint64_t *removed_stacks;
    float *cd;
    int32_t *is_special_bag;
    float *sp_scalars;      /* [n_items * 6] */

    /* Causal physics tables */
    float *c_star_hit;      /* [5 * N * N] */
    float *c_star_delta;    /* [5 * N * N] */
    float *c_star_hit_any;  /* [N * N] */
    float *c_empty_pref;    /* [5 * N] */
    float *c_bag_hit;       /* [N * N] */
    float *c_bag_delta;     /* [N * N] */

    /* Geometry per (item_idx * 4 + rot_idx): flat CSR arrays of (dr, dc) */
    int32_t *occ_off;       /* [n_items * 4 + 1] */
    int8_t  *occ_dr;
    int8_t  *occ_dc;

    int32_t *aff_off;       /* [(n_items * 4 * 5) + 1] */
    int8_t  *aff_dr;
    int8_t  *aff_dc;

    /* PlacementTableV3 flat arrays for spatial policy */
    int pl_ready;
    int32_t *pl_off;        /* [n_items + 1] */
    uint64_t *pl_occ_mask;
    uint64_t *pl_aff_masks; /* [n_pl * 5] */
    int32_t  *pl_oob;       /* [n_pl * 5] */
    uint64_t *pl_all_star;
    uint64_t *pl_adj4;
    float    *pl_cr;
    float    *pl_cc;
    int32_t  *pl_rot;
} CatalogState;

static CatalogState G_CAT = {0};

static void *dup_buf(const void *src, size_t nbytes) {
    void *p = malloc(nbytes > 0 ? nbytes : 1);
    if (p && nbytes > 0) memcpy(p, src, nbytes);
    return p;
}

static void init_bit_consts(void) {
    G_NOT_LEFT = 0;
    G_NOT_RIGHT = 0;
    G_NO_RIGHT1 = 0;
    G_NO_RIGHT2 = 0;
    for (int r = 0; r < ROWS; ++r) {
        for (int c = 0; c < COLS; ++c) {
            uint64_t bit = 1ULL << (r * COLS + c);
            if (c > 0) G_NOT_LEFT |= bit;
            if (c < COLS - 1) { G_NOT_RIGHT |= bit; G_NO_RIGHT1 |= bit; }
            if (c < COLS - 2) G_NO_RIGHT2 |= bit;
        }
    }
}

BPB_API int fast_init_catalog(
    int n_items,
    const int32_t *is_bag,
    const int32_t *n_cells,
    const int32_t *sockets,
    const int32_t *star_counts,
    const uint64_t *types_mask,
    const uint64_t *gained_stacks,
    const uint64_t *used_stacks,
    const uint64_t *removed_stacks,
    const float *cd,
    const int32_t *is_special_bag,
    const float *sp_scalars,
    const float *c_star_hit,
    const float *c_star_delta,
    const float *c_star_hit_any,
    const float *c_empty_pref,
    const float *c_bag_hit,
    const float *c_bag_delta,
    const int32_t *occ_off,
    const int8_t *occ_dr,
    const int8_t *occ_dc,
    const int32_t *aff_off,
    const int8_t *aff_dr,
    const int8_t *aff_dc
) {
    init_bit_consts();
    if (G_CAT.n_items > 0) {
        /* Re-init safe */
        free(G_CAT.is_bag); free(G_CAT.n_cells); free(G_CAT.sockets);
        free(G_CAT.star_counts); free(G_CAT.star_sum);
        free(G_CAT.types_mask); free(G_CAT.gained_stacks);
        free(G_CAT.used_stacks); free(G_CAT.removed_stacks);
        free(G_CAT.cd); free(G_CAT.is_special_bag); free(G_CAT.sp_scalars);
        free(G_CAT.c_star_hit); free(G_CAT.c_star_delta); free(G_CAT.c_star_hit_any);
        free(G_CAT.c_empty_pref); free(G_CAT.c_bag_hit); free(G_CAT.c_bag_delta);
        free(G_CAT.occ_off); free(G_CAT.occ_dr); free(G_CAT.occ_dc);
        free(G_CAT.aff_off); free(G_CAT.aff_dr); free(G_CAT.aff_dc);
    }
    G_CAT.n_items = n_items;
    size_t N = (size_t)n_items;
    G_CAT.is_bag         = (int32_t *)dup_buf(is_bag, N * sizeof(int32_t));
    G_CAT.n_cells        = (int32_t *)dup_buf(n_cells, N * sizeof(int32_t));
    G_CAT.sockets        = (int32_t *)dup_buf(sockets, N * sizeof(int32_t));
    G_CAT.star_counts    = (int32_t *)dup_buf(star_counts, N * 5 * sizeof(int32_t));
    G_CAT.star_sum       = (int32_t *)malloc(N * sizeof(int32_t));
    for (int i = 0; i < n_items; ++i) {
        int s = 0;
        for (int ci = 0; ci < 5; ++ci) s += star_counts[i * 5 + ci];
        G_CAT.star_sum[i] = s;
    }
    G_CAT.types_mask     = (uint64_t *)dup_buf(types_mask, N * sizeof(uint64_t));
    G_CAT.gained_stacks  = (uint64_t *)dup_buf(gained_stacks, N * sizeof(uint64_t));
    G_CAT.used_stacks    = (uint64_t *)dup_buf(used_stacks, N * sizeof(uint64_t));
    G_CAT.removed_stacks = (uint64_t *)dup_buf(removed_stacks, N * sizeof(uint64_t));
    G_CAT.cd             = (float *)dup_buf(cd, N * sizeof(float));
    G_CAT.is_special_bag = (int32_t *)dup_buf(is_special_bag, N * sizeof(int32_t));
    G_CAT.sp_scalars     = (float *)dup_buf(sp_scalars, N * 6 * sizeof(float));

    G_CAT.c_star_hit     = (float *)dup_buf(c_star_hit, 5 * N * N * sizeof(float));
    G_CAT.c_star_delta   = (float *)dup_buf(c_star_delta, 5 * N * N * sizeof(float));
    G_CAT.c_star_hit_any = (float *)dup_buf(c_star_hit_any, N * N * sizeof(float));
    G_CAT.c_empty_pref   = (float *)dup_buf(c_empty_pref, 5 * N * sizeof(float));
    G_CAT.c_bag_hit      = (float *)dup_buf(c_bag_hit, N * N * sizeof(float));
    G_CAT.c_bag_delta    = (float *)dup_buf(c_bag_delta, N * N * sizeof(float));

    size_t n_occ_tot = (size_t)occ_off[n_items * 4];
    G_CAT.occ_off = (int32_t *)dup_buf(occ_off, (N * 4 + 1) * sizeof(int32_t));
    G_CAT.occ_dr  = (int8_t *)dup_buf(occ_dr, n_occ_tot);
    G_CAT.occ_dc  = (int8_t *)dup_buf(occ_dc, n_occ_tot);

    size_t n_aff_tot = (size_t)aff_off[n_items * 4 * 5];
    G_CAT.aff_off = (int32_t *)dup_buf(aff_off, (N * 4 * 5 + 1) * sizeof(int32_t));
    G_CAT.aff_dr  = (int8_t *)dup_buf(aff_dr, n_aff_tot);
    G_CAT.aff_dc  = (int8_t *)dup_buf(aff_dc, n_aff_tot);
    return 0;
}

BPB_API int fast_init_placements(
    int n_items,
    const int32_t *pl_off,
    const uint64_t *pl_occ_mask,
    const uint64_t *pl_aff_masks,
    const int32_t *pl_oob,
    const uint64_t *pl_all_star,
    const uint64_t *pl_adj4,
    const float *pl_cr,
    const float *pl_cc,
    const int32_t *pl_rot
) {
    if (G_CAT.pl_ready) {
        free(G_CAT.pl_off); free(G_CAT.pl_occ_mask); free(G_CAT.pl_aff_masks);
        free(G_CAT.pl_oob); free(G_CAT.pl_all_star); free(G_CAT.pl_adj4);
        free(G_CAT.pl_cr); free(G_CAT.pl_cc); free(G_CAT.pl_rot);
    }
    size_t n_pl = (size_t)pl_off[n_items];
    G_CAT.pl_off       = (int32_t *)dup_buf(pl_off, ((size_t)n_items + 1) * sizeof(int32_t));
    G_CAT.pl_occ_mask  = (uint64_t *)dup_buf(pl_occ_mask, n_pl * sizeof(uint64_t));
    G_CAT.pl_aff_masks = (uint64_t *)dup_buf(pl_aff_masks, n_pl * 5 * sizeof(uint64_t));
    G_CAT.pl_oob       = (int32_t *)dup_buf(pl_oob, n_pl * 5 * sizeof(int32_t));
    G_CAT.pl_all_star  = (uint64_t *)dup_buf(pl_all_star, n_pl * sizeof(uint64_t));
    G_CAT.pl_adj4      = (uint64_t *)dup_buf(pl_adj4, n_pl * sizeof(uint64_t));
    G_CAT.pl_cr        = (float *)dup_buf(pl_cr, n_pl * sizeof(float));
    G_CAT.pl_cc        = (float *)dup_buf(pl_cc, n_pl * sizeof(float));
    G_CAT.pl_rot       = (int32_t *)dup_buf(pl_rot, n_pl * sizeof(int32_t));
    G_CAT.pl_ready = 1;
    return 0;
}

static inline void compute_occ_and_aff(
    int item_idx, int r0, int c0, int rot_idx,
    uint64_t *out_om, float *out_cr, float *out_cc,
    uint64_t out_am[5], int32_t out_oob[5]
) {
    int slot = item_idx * 4 + rot_idx;
    int s0 = G_CAT.occ_off[slot];
    int s1 = G_CAT.occ_off[slot + 1];
    uint64_t om = 0;
    int sr = 0, sc = 0, cnt = 0;
    for (int i = s0; i < s1; ++i) {
        int rr = r0 + G_CAT.occ_dr[i];
        int cc = c0 + G_CAT.occ_dc[i];
        if ((unsigned)rr < ROWS && (unsigned)cc < COLS) {
            om |= 1ULL << (rr * COLS + cc);
            sr += rr;
            sc += cc;
            cnt++;
        }
    }
    *out_om = om;
    if (cnt > 0) {
        *out_cr = (float)sr / (float)cnt;
        *out_cc = (float)sc / (float)cnt;
    } else {
        *out_cr = (float)r0;
        *out_cc = (float)c0;
    }
    if (G_CAT.star_sum[item_idx] == 0) {
        for (int ci = 0; ci < 5; ++ci) { out_am[ci] = 0; out_oob[ci] = 0; }
        return;
    }
    int base = slot * 5;
    for (int ci = 0; ci < 5; ++ci) {
        int a0 = G_CAT.aff_off[base + ci];
        int a1 = G_CAT.aff_off[base + ci + 1];
        uint64_t am = 0;
        int oob = 0;
        for (int i = a0; i < a1; ++i) {
            int rr = r0 + G_CAT.aff_dr[i];
            int cc = c0 + G_CAT.aff_dc[i];
            if ((unsigned)rr < ROWS && (unsigned)cc < COLS) {
                am |= 1ULL << (rr * COLS + cc);
            } else {
                oob++;
            }
        }
        out_am[ci] = am;
        out_oob[ci] = oob;
    }
}

/* ==================== 1. fast_compile_board ==================== */
BPB_API int fast_compile_board(
    int n_act,
    int n_tot,
    const int32_t *item_indices,
    const int32_t *pos_r,
    const int32_t *pos_c,
    const int32_t *rot_idx,
    const int32_t *crafted,
    const int32_t *gem_cnt,
    /* Outputs (caller preallocated) */
    float *node_meta,         /* [n_tot * 36] */
    float *occ_weights,       /* [n_tot * 63] */
    float *spatial,           /* [20 * 63] */
    int max_edges,
    int32_t *e_src,           /* [max_edges] */
    int32_t *e_dst,           /* [max_edges] */
    int32_t *e_type,          /* [max_edges] */
    float *e_feat,            /* [max_edges * 16] */
    int32_t *out_stats,       /* [2]: tot_bag_cells, tot_item_cells */
    float *out_star_hits,     /* [5] */
    float *out_empty_stars    /* [5] */
) {
    const int N_IT = G_CAT.n_items;
    memset(node_meta, 0, (size_t)n_tot * D_NODE_META * sizeof(float));
    memset(occ_weights, 0, (size_t)n_tot * CELLS * sizeof(float));
    memset(spatial, 0, C_SPATIAL_V5 * CELLS * sizeof(float));
    for (int ci = 0; ci < 5; ++ci) { out_star_hits[ci] = 0.0f; out_empty_stars[ci] = 0.0f; }

    int bag_occ[CELLS];
    int item_occ[CELLS];
    for (int b = 0; b < CELLS; ++b) { bag_occ[b] = -1; item_occ[b] = -1; }

    /* Max nodes in a valid board is <= 128; handle safely up to 256 */
    int cap_n = n_tot > 0 ? n_tot : 1;
    uint64_t node_om[256];
    uint64_t node_am[256][5];
    int32_t node_oob[256][5];
    float node_cr[256], node_cc[256];
    uint64_t item_bag_mask[256]; /* bitmask of bag_nodes (up to 64 bags) covering item u */
    int bag_node_to_bit[256];
    float n_bags_cov[256];
    float bag_cov_frac[256];
    float adj_deg[256];
    float in_star_deg[256][5];
    float out_star_deg[256][5];
    float out_empty_s[256][5];

    if (cap_n > 256) return -1;
    memset(item_bag_mask, 0, (size_t)cap_n * sizeof(uint64_t));
    memset(n_bags_cov, 0, (size_t)cap_n * sizeof(float));
    memset(bag_cov_frac, 0, (size_t)cap_n * sizeof(float));
    memset(adj_deg, 0, (size_t)cap_n * sizeof(float));
    memset(in_star_deg, 0, (size_t)cap_n * 5 * sizeof(float));
    memset(out_star_deg, 0, (size_t)cap_n * 5 * sizeof(float));
    memset(out_empty_s, 0, (size_t)cap_n * 5 * sizeof(float));

    int tot_bag_cells = 0;
    int tot_item_cells = 0;
    int bag_bit_cnt = 0;

    for (int u = 0; u < n_tot; ++u) {
        int ui = item_indices[u];
        int is_b = G_CAT.is_bag[ui];
        float *nm = node_meta + (size_t)u * D_NODE_META;
        if (u >= n_act) {
            nm[0] = -0.5f;
            nm[1] = -0.5f;
            nm[6] = is_b ? 1.0f : 0.0f;
            nm[7] = 1.0f;
            nm[8] = (float)crafted[u];
            nm[9] = (float)gem_cnt[u] * 0.25f;
            nm[10] = (float)G_CAT.sockets[ui] * 0.25f;
            continue;
        }
        int r0 = pos_r[u], c0 = pos_c[u], ri = rot_idx[u];
        compute_occ_and_aff(ui, r0, c0, ri, &node_om[u], &node_cr[u], &node_cc[u], node_am[u], node_oob[u]);
        uint64_t om = node_om[u];
        int nb = popcnt64(om);
        float inv_n = 1.0f / (float)(nb > 0 ? nb : 1);
        float *ow = occ_weights + (size_t)u * CELLS;
        const float *sc = G_CAT.sp_scalars + (size_t)ui * 6;

        if (is_b) {
            bag_node_to_bit[u] = (bag_bit_cnt < 64) ? bag_bit_cnt++ : 63;
            uint64_t m = om;
            while (m) {
                int bit = ctz64(m);
                ow[bit] = inv_n;
                if (bag_occ[bit] < 0) tot_bag_cells++;
                bag_occ[bit] = u;
                spatial[0 * CELLS + bit] = 1.0f;
                if (sc[5] != 0.0f) spatial[19 * CELLS + bit] += sc[5];
                m &= m - 1;
            }
        } else {
            float v_gem = (float)gem_cnt[u] * 0.25f;
            uint64_t m = om;
            while (m) {
                int bit = ctz64(m);
                ow[bit] = inv_n;
                if (item_occ[bit] < 0) tot_item_cells++;
                item_occ[bit] = u;
                spatial[1 * CELLS + bit] = 1.0f;
                spatial[13 * CELLS + bit] = sc[0];
                spatial[14 * CELLS + bit] = sc[1];
                spatial[15 * CELLS + bit] = sc[2];
                spatial[16 * CELLS + bit] = sc[3];
                spatial[17 * CELLS + bit] = sc[4];
                spatial[18 * CELLS + bit] = v_gem;
                m &= m - 1;
            }
        }
        nm[0] = (float)r0 / 6.0f;
        nm[1] = (float)c0 / 8.0f;
        nm[2 + ri] = 1.0f;
        nm[6] = is_b ? 1.0f : 0.0f;
        nm[7] = 0.0f;
        nm[8] = (float)crafted[u];
        nm[9] = (float)gem_cnt[u] * 0.25f;
        nm[10] = (float)G_CAT.sockets[ui] * 0.25f;
    }

    for (int b = 0; b < CELLS; ++b) {
        float v = spatial[0 * CELLS + b] - spatial[1 * CELLS + b];
        spatial[2 * CELLS + b] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }

    int n_e = 0;
    /* 1. Bag -> item edges (type 5) */
    for (int u = 0; u < n_act; ++u) {
        int ui = item_indices[u];
        if (G_CAT.is_bag[ui]) continue;
        int hit_bn[16];
        int hit_cnt[16];
        int n_hit = 0;
        int sum_ov = 0;
        uint64_t m = node_om[u];
        while (m) {
            int bit = ctz64(m);
            int bn = bag_occ[bit];
            if (bn >= 0) {
                sum_ov++;
                int found = -1;
                for (int j = 0; j < n_hit; ++j) {
                    if (hit_bn[j] == bn) { found = j; break; }
                }
                if (found >= 0) {
                    hit_cnt[found]++;
                } else if (n_hit < 16) {
                    hit_bn[n_hit] = bn;
                    hit_cnt[n_hit] = 1;
                    n_hit++;
                    item_bag_mask[u] |= (1ULL << bag_node_to_bit[bn]);
                }
            }
            m &= m - 1;
        }
        float n_bc = (float)n_hit;
        n_bags_cov[u] = n_bc;
        float inv_uc = 1.0f / (float)(G_CAT.n_cells[ui] > 0 ? G_CAT.n_cells[ui] : 1);
        bag_cov_frac[u] = (float)sum_ov * inv_uc;
        float u_cnorm = (float)G_CAT.n_cells[ui] / 9.0f;
        float nbc_clamped = n_bc > 1.0f ? n_bc : 1.0f;
        float f14 = 1.0f / nbc_clamped;
        float f15 = (n_bc > 4.0f ? 4.0f : n_bc) * 0.25f;

        for (int j = 0; j < n_hit; ++j) {
            if (n_e >= max_edges) break;
            int bn = hit_bn[j];
            int bi = item_indices[bn];
            int ov = hit_cnt[j];
            e_src[n_e] = bn;
            e_dst[n_e] = u;
            e_type[n_e] = 5;
            float *ef = e_feat + (size_t)n_e * D_EDGE_FEAT;
            float dr = (node_cr[u] - node_cr[bn]) / 6.0f;
            float dc = (node_cc[u] - node_cc[bn]) / 8.0f;
            ef[0] = (float)ov * inv_uc;
            ef[1] = (float)ov / (float)(G_CAT.n_cells[bi] > 0 ? G_CAT.n_cells[bi] : 1);
            ef[2] = (float)G_CAT.n_cells[bi] / 9.0f;
            ef[3] = u_cnorm;
            ef[4] = 0.0f; ef[5] = 0.0f; ef[6] = 0.0f;
            ef[7] = dr; ef[8] = dc; ef[9] = fabsf(dr) + fabsf(dc);
            ef[10] = 1.0f; ef[11] = 0.0f;
            ef[12] = G_CAT.c_bag_hit[(size_t)bi * N_IT + ui];
            ef[13] = G_CAT.c_bag_delta[(size_t)bi * N_IT + ui];
            ef[14] = f14;
            ef[15] = f15;
            n_e++;
        }
    }

    /* 2. Star edges (types 0..4) */
    for (int u = 0; u < n_act; ++u) {
        int ui = item_indices[u];
        if (G_CAT.star_sum[ui] == 0) continue;
        uint64_t u_bmask = item_bag_mask[u];
        uint64_t u_tm = G_CAT.types_mask[ui];
        uint64_t u_gs = G_CAT.gained_stacks[ui];
        uint64_t u_us = G_CAT.used_stacks[ui];
        uint64_t u_rs = G_CAT.removed_stacks[ui];
        float u_is_b = G_CAT.is_bag[ui] ? 1.0f : 0.0f;

        for (int ci = 0; ci < 5; ++ci) {
            uint64_t m = node_am[u][ci];
            if (!m) continue;
            int hit_v[32];
            int hit_c[32];
            int n_hv = 0;
            int empty_cnt = 0;
            float *sp_a = spatial + (3 + ci) * CELLS;
            float *sp_h = spatial + (8 + ci) * CELLS;
            while (m) {
                int bit = ctz64(m);
                sp_a[bit] += 0.25f;
                int v = item_occ[bit];
                if (v >= 0 && v != u) {
                    sp_h[bit] += 0.25f;
                    int found = -1;
                    for (int j = 0; j < n_hv; ++j) {
                        if (hit_v[j] == v) { found = j; break; }
                    }
                    if (found >= 0) hit_c[found]++;
                    else if (n_hv < 32) { hit_v[n_hv] = v; hit_c[n_hv] = 1; n_hv++; }
                } else {
                    empty_cnt++;
                }
                m &= m - 1;
            }
            out_empty_s[u][ci] = (float)empty_cnt;
            out_empty_stars[ci] += (float)empty_cnt;
            int st_i = G_CAT.star_counts[ui * 5 + ci];
            float star_tot = (float)(st_i > 0 ? st_i : 1);
            float inv_st = 1.0f / star_tot;
            float st_norm = star_tot * 0.125f;
            const float *c_sh_row = G_CAT.c_star_hit + ((size_t)ci * N_IT + ui) * N_IT;
            const float *c_sd_row = G_CAT.c_star_delta + ((size_t)ci * N_IT + ui) * N_IT;
            float c_ep = G_CAT.c_empty_pref[(size_t)ci * N_IT + ui];

            for (int j = 0; j < n_hv; ++j) {
                if (n_e >= max_edges) break;
                int v = hit_v[j];
                int vi = item_indices[v];
                int hcnt = hit_c[j];
                out_star_deg[u][ci] += 1.0f;
                in_star_deg[v][ci] += 1.0f;
                out_star_hits[ci] += 1.0f;
                int t_inter = popcnt64(u_tm & G_CAT.types_mask[vi]);
                int t_union = popcnt64(u_tm | G_CAT.types_mask[vi]);
                if (t_union < 1) t_union = 1;
                int s_gu = popcnt64(u_gs & G_CAT.used_stacks[vi]) + popcnt64(G_CAT.gained_stacks[vi] & u_us);
                int s_gr = popcnt64(u_gs & G_CAT.removed_stacks[vi]) + popcnt64(G_CAT.gained_stacks[vi] & u_rs);
                float same_bag = (u_bmask & item_bag_mask[v]) ? 1.0f : 0.0f;
                float dr = (node_cr[v] - node_cr[u]) / 6.0f;
                float dc = (node_cc[v] - node_cc[u]) / 8.0f;

                e_src[n_e] = u;
                e_dst[n_e] = v;
                e_type[n_e] = ci;
                float *ef = e_feat + (size_t)n_e * D_EDGE_FEAT;
                ef[0] = (float)hcnt * inv_st;
                ef[1] = (float)hcnt / (float)(G_CAT.n_cells[vi] > 0 ? G_CAT.n_cells[vi] : 1);
                ef[2] = st_norm;
                ef[3] = (float)t_inter / (float)t_union;
                ef[4] = (float)s_gu * 0.25f;
                ef[5] = (float)s_gr * 0.25f;
                ef[6] = same_bag;
                ef[7] = dr; ef[8] = dc; ef[9] = fabsf(dr) + fabsf(dc);
                ef[10] = u_is_b;
                ef[11] = G_CAT.is_bag[vi] ? 1.0f : 0.0f;
                ef[12] = c_sh_row[vi];
                ef[13] = c_sd_row[vi];
                ef[14] = c_ep;
                ef[15] = G_CAT.c_star_hit_any[(size_t)vi * N_IT + ui];
                n_e++;
            }
        }
    }

    /* 3. Spatial 4-adjacency edges (type 6) */
    uint8_t adj_seen[256 * 256 / 8];
    int adj_bytes = (n_act * n_act + 7) / 8;
    if (adj_bytes > (int)sizeof(adj_seen)) adj_bytes = (int)sizeof(adj_seen);
    memset(adj_seen, 0, (size_t)adj_bytes);

    for (int rr = 0; rr < ROWS; ++rr) {
        int base = rr * COLS;
        for (int cc = 0; cc < COLS; ++cc) {
            int u = item_occ[base + cc];
            if (u < 0) continue;
            for (int dir = 0; dir < 2; ++dir) {
                int v = -1;
                if (dir == 0 && cc + 1 < COLS) v = item_occ[base + cc + 1];
                else if (dir == 1 && rr + 1 < ROWS) v = item_occ[base + COLS + cc];
                if (v < 0 || v == u) continue;
                int a = u < v ? u : v;
                int b = u < v ? v : u;
                int key = a * n_act + b;
                if (adj_seen[key >> 3] & (1u << (key & 7))) continue;
                adj_seen[key >> 3] |= (uint8_t)(1u << (key & 7));
                adj_deg[u] += 1.0f;
                adj_deg[v] += 1.0f;
                if (n_e >= max_edges) continue;
                int ui = item_indices[u], vi = item_indices[v];
                float same_bag = (item_bag_mask[u] & item_bag_mask[v]) ? 1.0f : 0.0f;
                float dr = (node_cr[v] - node_cr[u]) / 6.0f;
                float dc = (node_cc[v] - node_cc[u]) / 8.0f;
                e_src[n_e] = u;
                e_dst[n_e] = v;
                e_type[n_e] = 6;
                float *ef = e_feat + (size_t)n_e * D_EDGE_FEAT;
                ef[0] = (dir == 0) ? 1.0f : 0.0f;
                ef[1] = (dir == 1) ? 1.0f : 0.0f;
                ef[2] = 0.0f; ef[3] = 0.0f; ef[4] = 0.0f; ef[5] = 0.0f;
                ef[6] = same_bag;
                ef[7] = dr; ef[8] = dc; ef[9] = fabsf(dr) + fabsf(dc);
                ef[10] = 0.0f; ef[11] = 0.0f;
                ef[12] = G_CAT.c_star_hit_any[(size_t)ui * N_IT + vi];
                ef[13] = G_CAT.c_star_hit_any[(size_t)vi * N_IT + ui];
                ef[14] = 0.0f; ef[15] = 0.0f;
                n_e++;
            }
        }
    }

    /* 4. Remaining node_meta slots (11..35) */
    for (int u = 0; u < n_act; ++u) {
        int ui = item_indices[u];
        float *nm = node_meta + (size_t)u * D_NODE_META;
        nm[11] = bag_cov_frac[u];
        nm[12] = (n_bags_cov[u] > 4.0f ? 4.0f : n_bags_cov[u]) * 0.25f;
        nm[13] = (adj_deg[u] > 8.0f ? 8.0f : adj_deg[u]) * 0.125f;
        for (int ci = 0; ci < 5; ++ci) {
            float v1 = in_star_deg[u][ci];  nm[14 + ci] = (v1 > 8.0f ? 8.0f : v1) * 0.125f;
            float v2 = out_star_deg[u][ci]; nm[19 + ci] = (v2 > 8.0f ? 8.0f : v2) * 0.125f;
            float v3 = out_empty_s[u][ci];  nm[24 + ci] = (v3 > 8.0f ? 8.0f : v3) * 0.125f;
            float v4 = (float)node_oob[u][ci]; nm[29 + ci] = (v4 > 8.0f ? 8.0f : v4) * 0.125f;
        }
        nm[34] = (float)G_CAT.n_cells[ui] / 9.0f;
        nm[35] = (float)G_CAT.star_sum[ui] / 12.0f;
    }

    out_stats[0] = tot_bag_cells;
    out_stats[1] = tot_item_cells;
    return n_e;
}

/* ==================== 2. fast_build_step_tensors ==================== */
/* Matches spatial_policy.py build_step_tensors() 100% bit-for-bit! */
BPB_API int fast_build_step_tensors(
    int u_idx,
    uint64_t bag_mask,
    uint64_t item_mask,
    int n_bags,
    const int32_t *bag_ids,
    const int32_t *bag_r,
    const int32_t *bag_c,
    const int32_t *bag_rot,
    int n_items_placed,
    const int32_t *it_ids,
    const int32_t *it_r,
    const int32_t *it_c,
    const int32_t *it_rot,
    /* Candidate selection: if n_cands_in >= 0, use cand_pl_idx[0..n_cands_in-1] (global pl indices),
     * else auto-filter valid placements for u_idx from G_CAT.pl_*! */
    int n_cands_in,
    const int32_t *cand_pl_idx_in,
    float rnd,
    int n_remaining,
    /* Outputs (caller preallocated for max K = 256) */
    int32_t *out_cand_local_idx,  /* [max_k]: local index inside PlacementTableV3.cands[u_idx] */
    float *out_spatial,           /* [18 * 63] */
    float *out_cand_feat,         /* [max_k * 48] */
    float *out_cand_occ_w,        /* [max_k * 63] */
    float *out_cand_star_w,       /* [max_k * 63] */
    float *out_ctx,               /* [4] */
    int32_t *out_item_id_grid,    /* [63] */
    int32_t *out_bag_id_grid      /* [63] */
) {
    const int N_IT = G_CAT.n_items;
    const int is_bag = G_CAT.is_bag[u_idx];
    const int pl_start = G_CAT.pl_off[u_idx];
    const int pl_end   = G_CAT.pl_off[u_idx + 1];

    int cand_gidx[256];
    int k = 0;
    if (n_cands_in >= 0) {
        k = n_cands_in > 256 ? 256 : n_cands_in;
        for (int i = 0; i < k; ++i) {
            cand_gidx[i] = pl_start + cand_pl_idx_in[i];
            out_cand_local_idx[i] = cand_pl_idx_in[i];
        }
    } else {
        if (is_bag) {
            for (int p = pl_start; p < pl_end; ++p) {
                if ((G_CAT.pl_occ_mask[p] & bag_mask) == 0ULL) {
                    out_cand_local_idx[k] = p - pl_start;
                    cand_gidx[k++] = p;
                }
            }
        } else {
            for (int p = pl_start; p < pl_end; ++p) {
                uint64_t om = G_CAT.pl_occ_mask[p];
                if (((om & bag_mask) == om) && ((om & item_mask) == 0ULL)) {
                    out_cand_local_idx[k] = p - pl_start;
                    cand_gidx[k++] = p;
                }
            }
        }
    }
    if (k == 0) return 0;

    memset(out_spatial, 0, C_POL_SPATIAL * CELLS * sizeof(float));
    memset(out_cand_feat, 0, (size_t)k * D_POL_CAND * sizeof(float));
    memset(out_cand_occ_w, 0, (size_t)k * CELLS * sizeof(float));
    memset(out_cand_star_w, 0, (size_t)k * CELLS * sizeof(float));
    for (int b = 0; b < CELLS; ++b) {
        out_item_id_grid[b] = -1;
        out_bag_id_grid[b] = -1;
    }

    int bag_node_grid[CELLS];
    int item_node_grid[CELLS];
    float causal_in_star_cell[CELLS];
    for (int b = 0; b < CELLS; ++b) {
        bag_node_grid[b] = -1;
        item_node_grid[b] = -1;
        causal_in_star_cell[b] = 0.0f;
    }

    uint64_t in_star_by_color[5] = {0, 0, 0, 0, 0};
    uint64_t causal_in_star_mask = 0;
    uint64_t same_bag_type_mask = 0;
    uint64_t bag_masks[64];
    float bag_bh[64], bag_bd[64];
    int nb_clamped = n_bags > 64 ? 64 : n_bags;

    for (int bi = 0; bi < nb_clamped; ++bi) {
        int bidx = bag_ids[bi];
        uint64_t bm, bam[5];
        int32_t boob[5];
        float bcr, bcc;
        compute_occ_and_aff(bidx, bag_r[bi], bag_c[bi], bag_rot[bi], &bm, &bcr, &bcc, bam, boob);
        bag_masks[bi] = bm;
        if (is_bag && bidx == u_idx) same_bag_type_mask |= bm;
        float bh = !is_bag ? G_CAT.c_bag_hit[(size_t)bidx * N_IT + u_idx] : 0.0f;
        float bd = !is_bag ? G_CAT.c_bag_delta[(size_t)bidx * N_IT + u_idx] : 0.0f;
        bag_bh[bi] = bh;
        bag_bd[bi] = bd;
        float v13 = !is_bag ? (bh * 0.5f + bd * 0.5f)
                            : (bidx == u_idx ? 1.0f : (G_CAT.is_special_bag[bidx] ? 0.4f : 0.1f));
        uint64_t m = bm;
        while (m) {
            int bit = ctz64(m);
            bag_node_grid[bit] = bi;
            out_bag_id_grid[bit] = bidx;
            out_spatial[0 * CELLS + bit] = 1.0f;
            out_spatial[13 * CELLS + bit] = v13;
            m &= m - 1;
        }
        if (G_CAT.star_sum[bidx] > 0) {
            for (int ci = 0; ci < 5; ++ci) {
                uint64_t am = bam[ci];
                if (!am) continue;
                in_star_by_color[ci] |= am;
                float ch = !is_bag ? G_CAT.c_star_hit[((size_t)ci * N_IT + bidx) * N_IT + u_idx] : 0.0f;
                float cd = !is_bag ? G_CAT.c_star_delta[((size_t)ci * N_IT + bidx) * N_IT + u_idx] : 0.0f;
                if (ch > 0.5f) causal_in_star_mask |= am;
                uint64_t tm = am;
                while (tm) {
                    int bit = ctz64(tm);
                    out_spatial[(3 + ci) * CELLS + bit] += 0.25f;
                    if (ch > 0.5f) {
                        out_spatial[(8 + ci) * CELLS + bit] += 0.5f + 0.5f * cd;
                        causal_in_star_cell[bit] += 0.5f + cd;
                    }
                    tm &= tm - 1;
                }
            }
        }
    }

    /* Bag seam channel (14) */
    for (int r = 0; r < ROWS; ++r) {
        int base = r * COLS;
        for (int c = 0; c < COLS; ++c) {
            int bn = bag_node_grid[base + c];
            if (bn < 0) continue;
            int seams = 0;
            if (c + 1 < COLS && bag_node_grid[base + c + 1] >= 0 && bag_node_grid[base + c + 1] != bn) seams++;
            if (c > 0 && bag_node_grid[base + c - 1] >= 0 && bag_node_grid[base + c - 1] != bn) seams++;
            if (r + 1 < ROWS && bag_node_grid[base + COLS + c] >= 0 && bag_node_grid[base + COLS + c] != bn) seams++;
            if (r > 0 && bag_node_grid[base - COLS + c] >= 0 && bag_node_grid[base - COLS + c] != bn) seams++;
            out_spatial[14 * CELLS + base + c] = (float)seams * 0.25f;
        }
    }

    uint64_t type_match_mask = 0;
    uint64_t stack_gu_mask = 0, stack_ug_mask = 0, stack_gr_mask = 0;
    uint64_t causal_out_masks[5] = {0, 0, 0, 0, 0};
    uint64_t u_tm = G_CAT.types_mask[u_idx];
    uint64_t u_gs = G_CAT.gained_stacks[u_idx];
    uint64_t u_us = G_CAT.used_stacks[u_idx];
    uint64_t u_rs = G_CAT.removed_stacks[u_idx];
    const int32_t *u_sc = G_CAT.star_counts + (size_t)u_idx * 5;

    for (int ni = 0; ni < n_items_placed; ++ni) {
        int vidx = it_ids[ni];
        uint64_t im, iam[5];
        int32_t ioob[5];
        float icr, icc;
        compute_occ_and_aff(vidx, it_r[ni], it_c[ni], it_rot[ni], &im, &icr, &icc, iam, ioob);
        float t_ov = (u_tm & G_CAT.types_mask[vidx]) ? 1.0f : 0.0f;
        if (t_ov > 0.0f) type_match_mask |= im;
        float s_gu = (u_gs & G_CAT.used_stacks[vidx]) ? 1.0f : 0.0f;
        float s_ug = (G_CAT.gained_stacks[vidx] & u_us) ? 1.0f : 0.0f;
        float s_gr = ((u_gs & G_CAT.removed_stacks[vidx]) || (G_CAT.gained_stacks[vidx] & u_rs)) ? 1.0f : 0.0f;
        if (s_gu > 0.0f) stack_gu_mask |= im;
        if (s_ug > 0.0f) stack_ug_mask |= im;
        if (s_gr > 0.0f) stack_gr_mask |= im;
        for (int ci = 0; ci < 5; ++ci) {
            if (u_sc[ci] > 0 && G_CAT.c_star_hit[((size_t)ci * N_IT + u_idx) * N_IT + vidx] > 0.5f) {
                causal_out_masks[ci] |= im;
            }
        }
        float vcd = G_CAT.cd[vidx];
        float cd_rate = (vcd > 1e-6f) ? (1.0f / (vcd > 0.5f ? vcd : 0.5f)) : 0.0f;
        float st_avg = (s_gu + s_ug + s_gr) / 3.0f;
        uint64_t m = im;
        while (m) {
            int bit = ctz64(m);
            out_item_id_grid[bit] = vidx;
            item_node_grid[bit] = ni;
            out_spatial[1 * CELLS + bit] = 1.0f;
            out_spatial[15 * CELLS + bit] = cd_rate;
            out_spatial[16 * CELLS + bit] = t_ov;
            out_spatial[17 * CELLS + bit] = st_avg;
            m &= m - 1;
        }
        if (G_CAT.star_sum[vidx] > 0) {
            for (int ci = 0; ci < 5; ++ci) {
                uint64_t am = iam[ci];
                if (!am) continue;
                in_star_by_color[ci] |= am;
                float ch = !is_bag ? G_CAT.c_star_hit[((size_t)ci * N_IT + vidx) * N_IT + u_idx] : 0.0f;
                float cd = !is_bag ? G_CAT.c_star_delta[((size_t)ci * N_IT + vidx) * N_IT + u_idx] : 0.0f;
                if (ch > 0.5f) causal_in_star_mask |= am;
                uint64_t tm = am;
                while (tm) {
                    int bit = ctz64(tm);
                    out_spatial[(3 + ci) * CELLS + bit] += 0.25f;
                    if (ch > 0.5f) {
                        out_spatial[(8 + ci) * CELLS + bit] += 0.5f + 0.5f * cd;
                        causal_in_star_cell[bit] += 0.5f + cd;
                    }
                    tm &= tm - 1;
                }
            }
        }
    }

    for (int b = 0; b < CELLS; ++b) {
        float v = out_spatial[0 * CELLS + b] - out_spatial[1 * CELLS + b];
        out_spatial[2 * CELLS + b] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }

    uint64_t free_mask = is_bag ? (FULL_BOARD_MASK & ~bag_mask) : (bag_mask & ~item_mask);
    int base_2x2 = count_2x2(free_mask);
    int base_3l  = count_3line(free_mask);
    uint64_t occ_cur = is_bag ? bag_mask : item_mask;
    uint64_t adj_occ = occ_cur ? adj4_mask(occ_cur) : 0ULL;
    uint64_t adj_same_bag = (is_bag && same_bag_type_mask) ? adj4_mask(same_bag_type_mask) : 0ULL;
    int u_nc = G_CAT.n_cells[u_idx] > 0 ? G_CAT.n_cells[u_idx] : 1;
    float inv_cells = 1.0f / (float)u_nc;
    int has_stars = G_CAT.star_sum[u_idx] > 0;
    int any_in_causal = causal_in_star_mask != 0ULL;
    uint64_t stack_any_mask = stack_gu_mask | stack_ug_mask | stack_gr_mask;
    int has_in_star = (in_star_by_color[0] | in_star_by_color[1] | in_star_by_color[2] | in_star_by_color[3] | in_star_by_color[4]) != 0ULL;

    /* Pre-filter causal bags */
    uint64_t cb_masks[64];
    float cb_bd[64];
    int n_cb = 0;
    if (!is_bag) {
        for (int bi = 0; bi < nb_clamped; ++bi) {
            if (bag_bh[bi] > 0.5f) {
                cb_masks[n_cb] = bag_masks[bi];
                cb_bd[n_cb] = bag_bd[bi];
                n_cb++;
            }
        }
    }

    for (int idx = 0; idx < k; ++idx) {
        int gp = cand_gidx[idx];
        uint64_t om = G_CAT.pl_occ_mask[gp];
        float *cf = out_cand_feat + (size_t)idx * D_POL_CAND;
        float *ow = out_cand_occ_w + (size_t)idx * CELLS;
        float *sw = out_cand_star_w + (size_t)idx * CELLS;

        cf[0] = G_CAT.pl_cr[gp] * (1.0f / 6.0f);
        cf[1] = G_CAT.pl_cc[gp] * (1.0f / 8.0f);
        cf[2 + G_CAT.pl_rot[gp]] = 1.0f;
        cf[6] = (float)G_CAT.n_cells[u_idx] * (1.0f / 9.0f);

        float in_causal_sum = 0.0f;
        uint64_t m = om;
        while (m) {
            int bit = ctz64(m);
            ow[bit] = inv_cells;
            if (any_in_causal) in_causal_sum += causal_in_star_cell[bit];
            m &= m - 1;
        }

        uint64_t all_star_m = G_CAT.pl_all_star[gp];
        float out_causal_delta_sum = 0.0f;
        if (has_stars) {
            const uint64_t *am5 = G_CAT.pl_aff_masks + (size_t)gp * 5;
            const int32_t *oob5 = G_CAT.pl_oob + (size_t)gp * 5;
            for (int ci = 0; ci < 5; ++ci) {
                uint64_t am = am5[ci];
                if (am) {
                    if (item_mask) {
                        cf[7 + ci] = (float)popcnt64(am & item_mask) * (1.0f / 6.0f);
                        if (type_match_mask) cf[12 + ci] = (float)popcnt64(am & type_match_mask) * (1.0f / 6.0f);
                        uint64_t cm_ci = causal_out_masks[ci];
                        if (cm_ci) {
                            uint64_t hm = am & cm_ci;
                            if (hm) {
                                cf[17 + ci] = (float)popcnt64(hm) * (1.0f / 6.0f);
                                uint64_t seen_lo = 0, seen_hi = 0;
                                const float *c_sd_row = G_CAT.c_star_delta + ((size_t)ci * N_IT + u_idx) * N_IT;
                                while (hm) {
                                    int bit = ctz64(hm);
                                    int vn = item_node_grid[bit];
                                    if (vn >= 0 && vn < 128) {
                                        int already = (vn < 64) ? (int)((seen_lo >> vn) & 1ULL) : (int)((seen_hi >> (vn - 64)) & 1ULL);
                                        if (!already) {
                                            if (vn < 64) seen_lo |= (1ULL << vn); else seen_hi |= (1ULL << (vn - 64));
                                            out_causal_delta_sum += c_sd_row[out_item_id_grid[bit]];
                                        }
                                    }
                                    hm &= hm - 1;
                                }
                            }
                        }
                    }
                    if (!is_bag) cf[22 + ci] = (float)popcnt64(am & free_mask) * (1.0f / 6.0f);
                }
                cf[27 + ci] = (float)oob5[ci] * (1.0f / 6.0f);
                if (has_in_star && in_star_by_color[ci]) {
                    cf[32 + ci] = (float)popcnt64(om & in_star_by_color[ci]) * 0.25f;
                }
            }
        } else if (has_in_star) {
            for (int ci = 0; ci < 5; ++ci) {
                if (in_star_by_color[ci]) cf[32 + ci] = (float)popcnt64(om & in_star_by_color[ci]) * 0.25f;
            }
        }

        if (all_star_m) {
            int ns = popcnt64(all_star_m);
            float inv_s = 1.0f / (float)ns;
            uint64_t sm = all_star_m;
            while (sm) {
                int bit = ctz64(sm);
                sw[bit] = inv_s;
                sm &= sm - 1;
            }
        }

        cf[37] = out_causal_delta_sum * 0.25f;
        if (any_in_causal) {
            cf[38] = (float)popcnt64(om & causal_in_star_mask) * 0.25f;
            cf[39] = in_causal_sum * 0.25f;
        }

        if (!is_bag) {
            int n_dist_b = 0;
            for (int bi = 0; bi < nb_clamped; ++bi) {
                if (om & bag_masks[bi]) n_dist_b++;
            }
            int n_caus_b = 0;
            float b_delta_s = 0.0f;
            for (int bi = 0; bi < n_cb; ++bi) {
                if (om & cb_masks[bi]) {
                    n_caus_b++;
                    b_delta_s += cb_bd[bi];
                }
            }
            cf[40] = (float)(n_dist_b > 6 ? 6 : n_dist_b) * 0.25f;
            cf[41] = (float)(n_caus_b > 6 ? 6 : n_caus_b) * 0.25f;
            cf[42] = b_delta_s * (1.0f / 3.0f);
        } else {
            cf[40] = adj_same_bag ? ((float)popcnt64(om & adj_same_bag) * inv_cells) : 0.0f;
            cf[41] = G_CAT.is_special_bag[u_idx] ? 1.0f : 0.0f;
            cf[42] = (fabsf(G_CAT.pl_cr[gp] - 3.0f) + fabsf(G_CAT.pl_cc[gp] - 4.0f)) * (1.0f / 7.0f);
        }

        if (stack_any_mask) {
            cf[43] = (float)popcnt64((all_star_m | G_CAT.pl_adj4[gp]) & stack_any_mask) * (1.0f / 6.0f);
        }
        cf[44] = adj_occ ? ((float)popcnt64(om & adj_occ) * inv_cells) : 0.0f;
        uint64_t rem_free = free_mask & ~om;
        cf[45] = (float)(count_2x2(rem_free) - base_2x2) * (1.0f / 6.0f);
        cf[46] = (float)(count_3line(rem_free) - base_3l) * 0.125f;
        cf[47] = has_stars ? 1.0f : 0.0f;
    }

    float fill_ratio = is_bag
        ? ((float)popcnt64(bag_mask) / 63.0f)
        : ((float)popcnt64(item_mask) / (float)(popcnt64(bag_mask) > 0 ? popcnt64(bag_mask) : 1));
    out_ctx[0] = rnd / 18.0f;
    out_ctx[1] = fill_ratio;
    float rem_f = (float)n_remaining / 40.0f;
    out_ctx[2] = rem_f > 1.0f ? 1.0f : rem_f;
    out_ctx[3] = is_bag ? 1.0f : 0.0f;
    return k;
}

/* ==================== 3. fast_affinity_score ==================== */
BPB_API float fast_affinity_score(
    int n_bags,
    const int32_t *bag_ids,
    const int32_t *bag_r,
    const int32_t *bag_c,
    const int32_t *bag_rot,
    int n_items_placed,
    const int32_t *it_ids,
    const int32_t *it_r,
    const int32_t *it_c,
    const int32_t *it_rot,
    int n_storage,
    const int32_t *sto_ids,
    int n_gems,
    const int32_t *gem_host_ids,
    const int32_t *gem_slots,
    const int32_t *gem_item_ids,
    const float *w_active,
    const float *w_storage,
    const float *a_bag,
    const float *a_star,
    const float *a_gem,
    const float *w_empty,
    const float *w_oob
) {
    const int N_IT = G_CAT.n_items;
    double energy = 0.0;
    for (int i = 0; i < n_storage; ++i) energy += w_storage[sto_ids[i]];
    for (int i = 0; i < n_gems; ++i) {
        energy += a_gem[((size_t)gem_slots[i] * N_IT + gem_host_ids[i]) * N_IT + gem_item_ids[i]];
    }

    int item_cell_idx[CELLS];
    int item_cell_node[CELLS];
    for (int b = 0; b < CELLS; ++b) { item_cell_idx[b] = -1; item_cell_node[b] = -1; }

    uint64_t bag_oms[64];
    uint64_t bag_ams[64][5];
    int32_t  bag_oobs[64][5];
    int nb = n_bags > 64 ? 64 : n_bags;
    for (int bi = 0; bi < nb; ++bi) {
        int bidx = bag_ids[bi];
        energy += w_active[bidx];
        float cr, cc;
        compute_occ_and_aff(bidx, bag_r[bi], bag_c[bi], bag_rot[bi], &bag_oms[bi], &cr, &cc, bag_ams[bi], bag_oobs[bi]);
    }

    uint64_t it_oms[128];
    uint64_t it_ams[128][5];
    int32_t  it_oobs[128][5];
    int ni_max = n_items_placed > 128 ? 128 : n_items_placed;
    for (int ni = 0; ni < ni_max; ++ni) {
        int idx = it_ids[ni];
        energy += w_active[idx];
        float cr, cc;
        compute_occ_and_aff(idx, it_r[ni], it_c[ni], it_rot[ni], &it_oms[ni], &cr, &cc, it_ams[ni], it_oobs[ni]);
        uint64_t m = it_oms[ni];
        while (m) {
            int bit = ctz64(m);
            item_cell_idx[bit] = idx;
            item_cell_node[bit] = ni;
            m &= m - 1;
        }
    }

    /* Bag -> item exact 1x per distinct overlapping bag */
    for (int ni = 0; ni < ni_max; ++ni) {
        uint64_t om = it_oms[ni];
        int ui = it_ids[ni];
        for (int bi = 0; bi < nb; ++bi) {
            if (om & bag_oms[bi]) {
                energy += a_bag[(size_t)bag_ids[bi] * N_IT + ui];
            }
        }
    }

    /* Star edges from bags */
    for (int bi = 0; bi < nb; ++bi) {
        int u_idx = bag_ids[bi];
        if (G_CAT.star_sum[u_idx] == 0) continue;
        for (int ci = 0; ci < 5; ++ci) {
            if (bag_oobs[bi][ci]) energy += (double)w_oob[(size_t)ci * N_IT + u_idx] * bag_oobs[bi][ci];
            uint64_t m = bag_ams[bi][ci];
            if (!m) continue;
            uint64_t seen_lo = 0, seen_hi = 0;
            int emp = 0;
            const float *as_row = a_star + ((size_t)ci * N_IT + u_idx) * N_IT;
            while (m) {
                int bit = ctz64(m);
                int vn = item_cell_node[bit];
                if (vn >= 0) {
                    int al = (vn < 64) ? (int)((seen_lo >> vn) & 1ULL) : (int)((seen_hi >> (vn - 64)) & 1ULL);
                    if (!al) {
                        if (vn < 64) seen_lo |= (1ULL << vn); else seen_hi |= (1ULL << (vn - 64));
                        energy += as_row[item_cell_idx[bit]];
                    }
                } else {
                    emp++;
                }
                m &= m - 1;
            }
            if (emp) energy += (double)w_empty[(size_t)ci * N_IT + u_idx] * emp;
        }
    }

    /* Star edges from items */
    for (int ni = 0; ni < ni_max; ++ni) {
        int u_idx = it_ids[ni];
        if (G_CAT.star_sum[u_idx] == 0) continue;
        for (int ci = 0; ci < 5; ++ci) {
            if (it_oobs[ni][ci]) energy += (double)w_oob[(size_t)ci * N_IT + u_idx] * it_oobs[ni][ci];
            uint64_t m = it_ams[ni][ci];
            if (!m) continue;
            uint64_t seen_lo = 0, seen_hi = 0;
            int emp = 0;
            const float *as_row = a_star + ((size_t)ci * N_IT + u_idx) * N_IT;
            while (m) {
                int bit = ctz64(m);
                int vn = item_cell_node[bit];
                if (vn >= 0 && vn != ni) {
                    int al = (vn < 64) ? (int)((seen_lo >> vn) & 1ULL) : (int)((seen_hi >> (vn - 64)) & 1ULL);
                    if (!al) {
                        if (vn < 64) seen_lo |= (1ULL << vn); else seen_hi |= (1ULL << (vn - 64));
                        energy += as_row[item_cell_idx[bit]];
                    }
                } else {
                    emp++;
                }
                m &= m - 1;
            }
            if (emp) energy += (double)w_empty[(size_t)ci * N_IT + u_idx] * emp;
        }
    }
    return (float)energy;
}
