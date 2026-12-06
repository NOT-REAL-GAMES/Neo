#ifndef NEO_RENDERER_H
#define NEO_RENDERER_H
#define NEO_RENDERER_HAS_GUEST_COMPOSITE 1
#define NEO_RENDERER_HAS_GUEST_RECTANGLE_CULL_CONTROL 1
#define NEO_RENDERER_HAS_GUEST_LUT 1
#define NEO_RENDERER_HAS_GUEST_DCC_INIT 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_PREFIX_INIT 1
#define NEO_RENDERER_HAS_GUEST_HDR_RECT_ARGS 1
#define NEO_RENDERER_HAS_GUEST_INDEXED 1
#define NEO_RENDERER_HAS_DEFERRED_DRAWS 1
#define NEO_RENDERER_HAS_GUEST_STRIP 1
#define NEO_RENDERER_HAS_GUEST_CURVE 1
#define NEO_RENDERER_HAS_GUEST_INDEXED_TEXTURED 1
#define NEO_RENDERER_HAS_GUEST_STENCIL_MESH 1
#define NEO_RENDERER_HAS_GUEST_STENCIL_MESH_WRITE_MASK 1
#define NEO_RENDERER_HAS_GUEST_STENCIL_MESH_EXPLICIT_SIDE 1
#define NEO_RENDERER_HAS_GUEST_MESH_COLOR 1
#define NEO_RENDERER_HAS_GUEST_MESH_COLOR_SIDE 1
#if defined(__linux__) && defined(__x86_64__)
#define NEO_RENDERER_HAS_GUEST_ALPHA8 1
#define NEO_RENDERER_HAS_GUEST_RAW_COLOR_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_NAVIGATION 1
#define NEO_RENDERER_HAS_GUEST_ALPHA_RECTANGLE 1
#define NEO_RENDERER_HAS_GUEST_BUFFER_OPS 1
#define NEO_RENDERER_HAS_GUEST_BUFFER_FILL 1
#define NEO_RENDERER_HAS_GUEST_IMAGE_OPS 1
#define NEO_RENDERER_HAS_GUEST_RAW_IMAGE_COPY 1
#define NEO_RENDERER_HAS_GUEST_WORKLIST 1
#define NEO_RENDERER_HAS_GUEST_TILE_LIST 1
#define NEO_RENDERER_HAS_GUEST_TILE_LIST_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_TILE_LIST_COLOR 1
#define NEO_RENDERER_HAS_GUEST_SCENE_COUNTER_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_CULL 1
#define NEO_RENDERER_HAS_GUEST_BVH_BOUNDS 1
#define NEO_RENDERER_HAS_GUEST_BVH_MORTON 1
#define NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM 1
#define NEO_RENDERER_HAS_GUEST_BVH_SORT 1
#define NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_SCAN 1
#define NEO_RENDERER_HAS_GUEST_BVH_TOPOLOGY 1
#define NEO_RENDERER_HAS_GUEST_BVH_RADIX_PASS 1
#define NEO_RENDERER_HAS_GUEST_STATIC_PLANE_CULL 1
#define NEO_RENDERER_HAS_GUEST_CLUSTER_PLANE_CULL 1
#define NEO_RENDERER_HAS_GUEST_CLUSTER_CULL 1
#define NEO_RENDERER_HAS_GUEST_INDIRECT_POINT 1
#define NEO_RENDERER_HAS_GUEST_INDIRECT_POINT_BATCH 1
#define NEO_RENDERER_HAS_GUEST_INDIRECT_POINT_STENCIL_REFERENCE 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_PAIR 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_DEPTH_HISTORY 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_QUAD 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_EXTENDED 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_DITHER 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_STANDALONE 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_GROUPED_DITHER 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_9302 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_7F03 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_8661 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_A57E 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_6DCE 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_93F3 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_WIDE 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_7AAE_A93A 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_5A3D 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_112B 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_TERRAIN_OVERLAY 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_WAVE32_DECAL 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_C939 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_BB19 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_175D 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_53EF 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_EAF9 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_E075 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_E959 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_5AAF 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_9546 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_A209 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_A209_FOLD3 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_3E75 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_74DF 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_74DF_FOLD3 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_ACE_GROUPED 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_C94D_907E 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_INDEXED 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_INDEXED_2897 1
#define NEO_RENDERER_HAS_GUEST_WORLD_MRT_16D7 1
#define NEO_RENDERER_HAS_GUEST_WORKLIST_PACKED_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_HALF_DOT 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_D16_COPY 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_TRANSFORM 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_SMALL_PROJECT 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_SCATTER 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_INITIALIZER 1
#define NEO_RENDERER_HAS_GUEST_PACKED_GRID_PERMUTE_CONCAT 1
#define NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT 1
#define NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT_34 1
#define NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT_68 1
#define NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT_BATCH 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS 1
#define NEO_RENDERER_HAS_GPU_DEPTH_ATLAS_VALIDATION 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS_TABLE 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS_WEIGHTED 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS_703E 1
#define NEO_RENDERER_HAS_GUEST_COLOR_ATLAS 1
#define NEO_RENDERER_HAS_GUEST_INDEXED_VANITY 1
#define NEO_RENDERER_HAS_GUEST_INDEXED_VANITY_ALPHA8 1
#define NEO_RENDERER_HAS_GUEST_ATLAS_COPY 1
#define NEO_RENDERER_HAS_GUEST_ATLAS_STAMP 1
#define NEO_RENDERER_HAS_GUEST_DOWNSAMPLE 1
#define NEO_RENDERER_HAS_GUEST_DOWNSAMPLE_TWO_OUTPUTS 1
#define NEO_RENDERER_HAS_GUEST_FP16_MIPS 1
#define NEO_RENDERER_HAS_GUEST_FP16_DRAW 1
#define NEO_RENDERER_HAS_GUEST_FP16_REDUCE 1
#define NEO_RENDERER_HAS_GUEST_SCENE_LIGHT 1
#define NEO_RENDERER_HAS_GUEST_SCENE_VOLUME 1
#define NEO_RENDERER_HAS_GUEST_SCENE_INDIRECT 1
#define NEO_RENDERER_HAS_GUEST_SCENE_POST 1
#define NEO_RENDERER_HAS_GUEST_SCENE_LIGHTING_EXPAND 1
#define NEO_RENDERER_HAS_GUEST_SCENE_MATERIAL_TAIL 1
#define NEO_RENDERER_HAS_GUEST_VISIBILITY 1
#define NEO_RENDERER_HAS_GUEST_MESH_PREPARE 1
#define NEO_RENDERER_HAS_GUEST_STREAM_SKIN 1
#define NEO_RENDERER_HAS_GUEST_STREAM_SKIN_RETENTION 1
#define NEO_RENDERER_HAS_GUEST_TERRAIN_SKIN 1
#define NEO_RENDERER_HAS_GUEST_TERRAIN_SKIN_BINDINGS 1
#define NEO_RENDERER_HAS_GUEST_BLOCK_ENCODE 1
#define NEO_RENDERER_HAS_GUEST_BLOCK_BC1 1
#define NEO_RENDERER_HAS_GUEST_ATLAS_BC1 1
#define NEO_RENDERER_HAS_GUEST_STENCIL_FILTER 1
#define NEO_RENDERER_HAS_GUEST_STENCIL_MATERIAL 1
#define NEO_RENDERER_HAS_GUEST_RGB10_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_BLOCK_COPY 1
#define NEO_RENDERER_HAS_GUEST_MRT 1
#define NEO_RENDERER_HAS_GUEST_MRT_EXTENDED_VIEWS 1
#define NEO_RENDERER_HAS_GPU_MRT_SELECTION 1
#define NEO_RENDERER_HAS_GUEST_MATERIAL 1
#define NEO_RENDERER_HAS_GPU_MATERIAL_SELECTION 1
#define NEO_RENDERER_HAS_GUEST_MATERIAL_MIP_ZERO 1
#define NEO_RENDERER_HAS_GUEST_MATERIAL_MRT2 1
#define NEO_RENDERER_HAS_GPU_MATERIAL_MRT2_SELECTION 1
#define NEO_RENDERER_HAS_GUEST_BLUR 1
#define NEO_RENDERER_HAS_GUEST_PROCEDURAL 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_RECTANGLE 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID_FOLLOWUP 1
#define NEO_RENDERER_HAS_GUEST_DEPTH_PROJECTION 1
#define NEO_RENDERER_HAS_GUEST_PROJECTED_VISIBILITY 1
#define NEO_RENDERER_HAS_GUEST_MULTI_IMAGE_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_ATLAS_TAIL_CLEAR 1
#define NEO_RENDERER_HAS_GUEST_VOLUME 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_UPLOAD 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_PROPAGATION 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_PROPAGATION_MIXED 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_FILTER 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_FILTER_MIXED 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_RELAXATION 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_CORRECTION 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_INDEX 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_RECORD 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_TERRAIN 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_SHAPE_FORCE 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_BOUNDARY 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_REDUCTION 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_RECOMBINE 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_CLUSTER 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_SCENE 1
#define NEO_RENDERER_HAS_GUEST_VOLUME_SCENE_SEQUENCE 1
#define NEO_RENDERER_HAS_GUEST_RECIPROCAL 1
#define NEO_RENDERER_HAS_GUEST_TILE_LIST_SETUP 1
#define NEO_RENDERER_HAS_GUEST_TILE_LIST_RASTER_SETUP 1
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NEO_RENDERER_ABI_VERSION = 3,
    NEO_RENDERER_SMOKE_WIDTH = 64,
    NEO_RENDERER_SMOKE_HEIGHT = 64,
    NEO_RENDERER_OK = 0,
    NEO_RENDERER_INVALID_ARGUMENT = 1,
    NEO_RENDERER_UNAVAILABLE = 2,
    NEO_RENDERER_GPU_ERROR = 3,
    NEO_RENDERER_INTERNAL_ERROR = 4,
    NEO_GUEST_RECTANGLE_DISABLE_BACKFACE_CULL = 1,
};

typedef struct NeoRenderer NeoRenderer;

typedef struct NeoRendererConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    /* UTF-8 render node path. NULL or an empty string selects a supported device. */
    const char* render_node;
} NeoRendererConfig;

typedef struct NeoGuestComputeRequest {
    uint32_t struct_size;
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t initiator;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint64_t output_guest_va;
} NeoGuestComputeRequest;

typedef struct NeoGuestDrawRequest {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
} NeoGuestDrawRequest;

typedef struct NeoGuestRectangleRequest {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
    /* Zero culls back faces. NEO_GUEST_RECTANGLE_DISABLE_BACKFACE_CULL draws both faces. */
    uint32_t reserved;
    uint64_t gs_descriptors;
    uint64_t gs_metadata;
    uint64_t ps_root;
} NeoGuestRectangleRequest;

typedef struct NeoGuestCompositeRequest {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
    uint32_t reserved;
    uint64_t gs_descriptors;
    uint64_t gs_metadata;
    uint64_t gs_root;
    uint64_t ps_root;
    uint64_t texture_guest_va;
    uint32_t texture_width;
    uint32_t texture_height;
} NeoGuestCompositeRequest;

typedef struct NeoGuestReadRange {
    uint64_t address;
    const uint8_t* bytes;
    size_t size;
} NeoGuestReadRange;

#ifdef NEO_RENDERER_HAS_GUEST_PROCEDURAL
typedef struct NeoGuestProceduralRequest {
    uint32_t struct_size;
    uint32_t pipe_bank_xor;
    uint64_t gs_vsharp;
} NeoGuestProceduralRequest;

typedef struct NeoGuestProceduralTarget {
    uint32_t width;
    uint32_t height;
    /* PS5 texture format number. */
    uint32_t format;
    uint32_t bytes_per_pixel;
    uint32_t shader_color_format;
    uint32_t shader_mask;
    uint64_t tight_bytes;
    uint64_t tiled_bytes;
} NeoGuestProceduralTarget;
#endif

typedef struct NeoGuestIndexedRequest {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t index_count;
    uint32_t max_index_count;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
    uint32_t reserved;
    uint64_t indices;
    uint64_t gs_constants_root;
    uint64_t gs_descriptors;
    uint64_t gs_metadata;
} NeoGuestIndexedRequest;

#ifdef NEO_RENDERER_HAS_GUEST_NAVIGATION
typedef struct NeoGuestNavigationInputs {
    uint32_t struct_size;
    uint32_t sampler_index;
    uint64_t ps_global;
    NeoGuestReadRange static_alpha;
    NeoGuestReadRange ordered_alpha;
} NeoGuestNavigationInputs;
#endif

typedef struct NeoGuestIndexedTextureInputs {
    uint32_t struct_size;
    uint32_t sampler_index;
    uint64_t ps_global;
    NeoGuestReadRange texture;
} NeoGuestIndexedTextureInputs;

#ifdef NEO_RENDERER_HAS_GUEST_INDEXED_VANITY
typedef struct NeoGuestIndexedVanityInputs {
    uint32_t struct_size;
    uint32_t sampler_index;
    uint64_t ps_global;
    NeoGuestReadRange noise;
    NeoGuestReadRange texture;
} NeoGuestIndexedVanityInputs;
#endif

typedef struct NeoGuestStencilMeshRequest {
    uint32_t struct_size;
    uint32_t point_count;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
    uint64_t srt;
    uint64_t packed_vertex_stream;
    uint64_t packed_vertex_bytes;
} NeoGuestStencilMeshRequest;

typedef struct NeoGuestMeshColorRequest {
    NeoGuestStencilMeshRequest mesh;
    uint64_t ps_global;
} NeoGuestMeshColorRequest;

enum {
    NEO_GUEST_MESH_COLOR_TEXTURE_GUEST_TILED = 1,
    NEO_GUEST_MESH_COLOR_TEXTURE_RESOLVED_RGBA8 = 2,
};

typedef struct NeoGuestMeshColorTexture {
    uint32_t slot;
    uint32_t kind;
    NeoGuestReadRange source;
} NeoGuestMeshColorTexture;

#if defined(NEO_RENDERER_HAS_GUEST_MRT)
typedef struct NeoGuestMrtRequest {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t ps_global;
    uint64_t ps_srt;
} NeoGuestMrtRequest;

typedef struct NeoGuestMrtTexture {
    uint32_t slot;
    uint32_t reserved;
    NeoGuestReadRange source;
} NeoGuestMrtTexture;
#endif

typedef struct NeoGuestStripRequest {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t gs_rsrc1;
    uint32_t gs_rsrc2;
    uint32_t ps_rsrc1;
    uint32_t ps_rsrc2;
    uint32_t reserved;
    uint64_t srt;
    uint64_t gs_descriptors;
    uint64_t gs_metadata;
} NeoGuestStripRequest;

enum {
    NEO_GUEST_TEXTURE_LINEAR_R8 = 1,
    NEO_GUEST_TEXTURE_RESOLVED_RGBA8 = 2,
};

typedef struct NeoGuestStripTexture {
    uint32_t kind;
    uint32_t width;
    uint32_t height;
    uint32_t reserved;
    uint64_t address;
    const uint8_t* bytes;
    size_t size;
} NeoGuestStripTexture;

typedef struct NeoGuestLutRequest {
    uint32_t struct_size;
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t initiator;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t user_data[4];
} NeoGuestLutRequest;

typedef struct NeoGuestLutInputs {
    uint32_t struct_size;
    uint32_t input_packed;
    NeoGuestReadRange srt;
    NeoGuestReadRange constants[2];
    NeoGuestReadRange input_image;
    NeoGuestReadRange output_before;
} NeoGuestLutInputs;

typedef struct NeoGuestCurveInputs {
    uint32_t struct_size;
    uint32_t reserved;
    NeoGuestReadRange srt;
    NeoGuestReadRange coefficients;
    NeoGuestReadRange constants;
    NeoGuestReadRange output_before;
} NeoGuestCurveInputs;

typedef struct NeoGuestDccInitRequest {
    uint32_t struct_size;
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t initiator;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t user_data[8];
} NeoGuestDccInitRequest;

#if defined(NEO_RENDERER_HAS_GUEST_BUFFER_OPS) || defined(NEO_RENDERER_HAS_GUEST_IMAGE_OPS)
typedef struct NeoGuestBufferRange {
    uint64_t address;
    uint64_t bytes;
} NeoGuestBufferRange;

#ifdef NEO_RENDERER_HAS_GUEST_MRT
enum { NEO_GUEST_MRT_MAX_TEXTURES = 8 };
enum { NEO_GUEST_MRT_MAX_EXTENDED_TEXTURES = 41 };
typedef struct NeoGuestMrtView {
    uint32_t slot;
    uint32_t reserved;
    uint64_t descriptor_address;
    NeoGuestBufferRange source;
} NeoGuestMrtView;

typedef struct NeoGuestMrtViews {
    uint32_t count;
    uint32_t reserved;
    NeoGuestMrtView views[NEO_GUEST_MRT_MAX_TEXTURES];
} NeoGuestMrtViews;

typedef struct NeoGuestMrtViewsExtended {
    uint32_t count;
    uint32_t reserved;
    NeoGuestMrtView views[NEO_GUEST_MRT_MAX_EXTENDED_TEXTURES];
} NeoGuestMrtViewsExtended;
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BUFFER_OPS
typedef struct NeoGuestSparseClearOutput {
    uint64_t guest_va;
    uint32_t stride_bytes;
    uint32_t count;
    uint32_t value;
} NeoGuestSparseClearOutput;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_IMAGE_OPS
typedef struct NeoGuestImageOpRequest {
    uint32_t struct_size;
    /* Raw DISPATCH_DIRECT dimensions. Under initiator 0x61 these are thread counts. */
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t initiator;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t user_data[12];
} NeoGuestImageOpRequest;

#ifdef NEO_RENDERER_HAS_GUEST_RECIPROCAL
/* Supply the original 24-byte SRT and one DWORD each at frame+0x48 and +0x50.
 * Validate returns the exact guest destination. Execute writes exactly 16
 * bytes after verified native completion. Outputs and errors must be disjoint from inputs. */
int32_t neo_renderer_validate_guest_reciprocal(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* scalar_0,
    const NeoGuestReadRange* scalar_1, NeoGuestBufferRange* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_reciprocal(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* scalar_0, const NeoGuestReadRange* scalar_1,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_MULTI_IMAGE_CLEAR
typedef struct NeoGuestMultiImageClearViews {
    uint32_t output_count;
    uint32_t requires_before;
    NeoGuestBufferRange outputs[4];
} NeoGuestMultiImageClearViews;

typedef struct NeoGuestMultiImageClearOutput {
    uint64_t address;
    uint8_t* bytes;
    size_t size;
} NeoGuestMultiImageClearOutput;

/* Output spans marked requires_before must contain prior guest bytes. The
 * 16-DWORD atlas clear takes a 32-byte SRT and NULL for constants. */
int32_t neo_renderer_validate_guest_multi_image_clear(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestMultiImageClearViews* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_multi_image_clear(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, const NeoGuestMultiImageClearOutput* outputs,
    size_t output_count, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID
typedef struct NeoGuestDepthPyramidInputs {
    uint32_t struct_size;
    uint32_t reserved;
    NeoGuestReadRange global_srt;
    NeoGuestReadRange local_srt;
    NeoGuestReadRange global_constants;
    NeoGuestReadRange local_constants;
} NeoGuestDepthPyramidInputs;

typedef struct NeoGuestDepthPyramidViews {
    NeoGuestBufferRange global_image;
    NeoGuestBufferRange global_mip;
    NeoGuestBufferRange depth;
    NeoGuestBufferRange depth_metadata;
    NeoGuestBufferRange output;
    NeoGuestBufferRange mips[4];
} NeoGuestDepthPyramidViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID_FOLLOWUP
typedef struct NeoGuestDepthPyramidMip {
    uint32_t level;
    uint32_t reserved;
    NeoGuestBufferRange data;
} NeoGuestDepthPyramidMip;

typedef struct NeoGuestDepthPyramidFollowupViews {
    NeoGuestBufferRange allocation;
    NeoGuestDepthPyramidMip source;
    uint32_t output_count;
    uint32_t reserved;
    NeoGuestDepthPyramidMip outputs[4];
} NeoGuestDepthPyramidFollowupViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_CULL
typedef struct NeoGuestCullPlan NeoGuestCullPlan;
typedef struct NeoGuestCullViews {
    NeoGuestBufferRange counts;
    NeoGuestBufferRange list;
} NeoGuestCullViews;
typedef int32_t (*NeoGuestCullRead)(void* userdata, uint64_t address,
                                    uint8_t* output, size_t size);
#endif

#if defined(NEO_RENDERER_HAS_GUEST_BVH_BOUNDS) || defined(NEO_RENDERER_HAS_GUEST_BVH_MORTON) || \
    defined(NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_CLEAR) || defined(NEO_RENDERER_HAS_GUEST_BVH_SORT) || \
    defined(NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM) || defined(NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_SCAN) || \
    defined(NEO_RENDERER_HAS_GUEST_BVH_TOPOLOGY) || defined(NEO_RENDERER_HAS_GUEST_BVH_RADIX_PASS) || \
    defined(NEO_RENDERER_HAS_GUEST_BVH_LEAF)
typedef struct NeoGuestBvhDispatchRequest {
    uint32_t struct_size;
    /* Raw DISPATCH_DIRECT dimensions. With initiator 0x61 these are thread counts. */
    uint32_t groups[3];
    uint32_t threads[3];
    uint32_t initiator;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t user_data[15];
} NeoGuestBvhDispatchRequest;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_BOUNDS
/* Replay the bounds dispatch with ordered guest inputs. The six floats are
 * copied to output after the native fence. The caller publishes them to guest memory. */
int32_t neo_renderer_execute_guest_bvh_bounds(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata, uint64_t expected_output_guest_va,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_MORTON
/* Replay the ordered Morton pass and copy its completed records to output.
 * The caller publishes the reserved slice to guest memory. */
int32_t neo_renderer_execute_guest_bvh_morton(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata, uint64_t expected_output_guest_va,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_CLEAR
/* Check the inline histogram V# and replay its clear in private storage. */
int32_t neo_renderer_validate_guest_bvh_histogram_clear(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_bvh_histogram_clear(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, uint64_t expected_output_guest_va, uint8_t* output, size_t output_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM
typedef struct NeoGuestBvhHistogramViews {
    NeoGuestBufferRange descriptor_block;
    NeoGuestBufferRange morton_records;
    /* The contiguous histogram, per-group scratch, and digit counters. */
    NeoGuestBufferRange outputs[3];
} NeoGuestBvhHistogramViews;

int32_t neo_renderer_validate_guest_bvh_histogram(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBvhHistogramViews* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_bvh_histogram(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata, uint64_t expected_output_guest_va,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_HISTOGRAM_SCAN
typedef struct NeoGuestBvhHistogramScanViews {
    NeoGuestBufferRange descriptor_block;
    NeoGuestBufferRange histogram;
} NeoGuestBvhHistogramScanViews;

/* The caller proves the ordered FC30 retirement and publishes only the histogram. */
int32_t neo_renderer_validate_guest_bvh_histogram_scan(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBvhHistogramScanViews* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_bvh_histogram_scan(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, uint32_t producer_groups, NeoGuestCullRead read, void* userdata,
    uint64_t expected_output_guest_va, uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_RADIX_PASS
typedef struct NeoGuestBvhRadixPlan NeoGuestBvhRadixPlan;
typedef struct NeoGuestBvhRadixViews {
    NeoGuestBufferRange descriptor_block;
    NeoGuestBufferRange source;
    NeoGuestBufferRange destination;
    NeoGuestBufferRange prefix_row;
    NeoGuestBufferRange scratch;
    NeoGuestBufferRange counter;
    uint32_t digit;
    uint32_t reserved;
} NeoGuestBvhRadixViews;
typedef struct NeoGuestBvhRadixOutput {
    NeoGuestBufferRange range;
    uint8_t* data;
} NeoGuestBvhRadixOutput;

enum {
    NEO_GUEST_BVH_RADIX_READ_DESCRIPTOR_BLOCK = 0,
    NEO_GUEST_BVH_RADIX_READ_MORTON_RECORDS = 1,
    NEO_GUEST_BVH_RADIX_READ_SCANNED_HISTOGRAM = 2,
    NEO_GUEST_BVH_RADIX_READ_SCRATCH = 3,
    NEO_GUEST_BVH_RADIX_READ_INITIALIZED_COUNTER = 4,
};

typedef int32_t (*NeoGuestBvhRadixRead)(void* userdata, uint32_t role, uint64_t address,
                                        uint8_t* output, size_t bytes);

int32_t neo_renderer_inspect_guest_bvh_radix_pass(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBvhRadixViews* views, char* error, size_t error_cap);
int32_t neo_renderer_validate_guest_bvh_radix_pass(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBvhRadixRead read, void* userdata, NeoGuestBvhRadixPlan** plan,
    NeoGuestBvhRadixViews* views, char* error, size_t error_cap);
/* Supply destination records, tagged scratch and current counter in that order. */
int32_t neo_renderer_execute_guest_bvh_radix_pass(
    NeoRenderer* renderer, const NeoGuestBvhRadixPlan* plan, const NeoGuestBvhRadixOutput* outputs,
    size_t output_count, char* error, size_t error_cap);
void neo_renderer_destroy_guest_bvh_radix_pass(NeoGuestBvhRadixPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_TOPOLOGY
typedef struct NeoGuestBvhTopologyViews {
    NeoGuestBufferRange work;
    NeoGuestBufferRange lookup;
    NeoGuestBufferRange morton;
    NeoGuestBufferRange parent_root;
    /* Leaf remap, internal nodes and parent links after the root DWORD. */
    NeoGuestBufferRange outputs[3];
} NeoGuestBvhTopologyViews;

/* Resolve the typed views from the exact original 280-byte work upload. */
int32_t neo_renderer_validate_guest_bvh_topology(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    const uint8_t* work_upload, size_t work_bytes, NeoGuestBvhTopologyViews* output,
    char* error, size_t error_cap);
/* Return verified bytes packed in outputs[] order after the native fence. */
int32_t neo_renderer_execute_guest_bvh_topology(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata,
    const NeoGuestBvhTopologyViews* expected_views, uint8_t* output, size_t output_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_LEAF
typedef struct NeoGuestBvhLeafPlan NeoGuestBvhLeafPlan;
typedef struct NeoGuestBvhLeafViews {
    NeoGuestBufferRange work;
    NeoGuestBufferRange geometry_flags;
    NeoGuestBufferRange positions;
    NeoGuestBufferRange object_ids;
    /* Zero ranges when the original mode does not consume F961. */
    NeoGuestBufferRange remap;
    NeoGuestBufferRange link_storage;
} NeoGuestBvhLeafViews;

typedef struct NeoGuestBvhLeafPrepared {
    NeoGuestBvhLeafPlan* plan;
    size_t range_count;
    size_t output_bytes;
} NeoGuestBvhLeafPrepared;

typedef enum NeoGuestBvhLeafReadKind {
    NEO_GUEST_BVH_LEAF_READ_WORK = 0,
    NEO_GUEST_BVH_LEAF_READ_GEOMETRY = 1,
    NEO_GUEST_BVH_LEAF_READ_F961_REMAP = 2,
    NEO_GUEST_BVH_LEAF_READ_POSITION_PREIMAGE = 3,
    NEO_GUEST_BVH_LEAF_READ_OBJECT_PREIMAGE = 4,
    NEO_GUEST_BVH_LEAF_READ_LINK_PREIMAGE = 5,
} NeoGuestBvhLeafReadKind;

typedef int32_t (*NeoGuestBvhLeafRead)(void* userdata, uint32_t kind, uint64_t address,
                                      uint8_t* output, size_t size);

/* Flags carry original compute user SGPR 15. Validate uses the original inline work upload.
 * Prepare requires matching ordered work and retired typed resources. */
int32_t neo_renderer_validate_guest_bvh_leaf(
    const NeoGuestBvhDispatchRequest* request, uint32_t flags, const uint32_t* code,
    size_t code_dwords, const uint8_t* work_upload, size_t work_bytes,
    NeoGuestBvhLeafViews* output, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_bvh_leaf(
    const NeoGuestBvhDispatchRequest* request, uint32_t flags, const uint32_t* code,
    size_t code_dwords, const NeoGuestBvhLeafViews* expected, NeoGuestBvhLeafRead read,
    void* userdata, NeoGuestBvhLeafPrepared* output, char* error, size_t error_cap);
int32_t neo_renderer_guest_bvh_leaf_write_ranges(
    const NeoGuestBvhLeafPlan* plan, NeoGuestBufferRange* output, size_t range_count,
    char* error, size_t error_cap);
/* Verified output bytes are packed in write-range order. The caller owns publication. */
int32_t neo_renderer_execute_guest_bvh_leaf(
    NeoRenderer* renderer, const NeoGuestBvhLeafPlan* plan, uint8_t* output, size_t output_bytes,
    char* error, size_t error_cap);
void neo_renderer_destroy_guest_bvh_leaf_plan(NeoGuestBvhLeafPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BVH_SORT
/* Check the sort range, then return only the sorted records after the native fence. */
int32_t neo_renderer_validate_guest_bvh_sort(
    const NeoGuestBvhDispatchRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_bvh_sort(
    NeoRenderer* renderer, const NeoGuestBvhDispatchRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata, uint64_t expected_output_guest_va,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_RGB10_CLEAR
/* Clear the validated portion of an ordered guest-tiled RGB10A2 allocation.
 * On success, storage contains the updated allocation with untouched bytes preserved. */
int32_t neo_renderer_validate_guest_rgb10_clear(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_rgb10_clear(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata, uint8_t* storage, size_t storage_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_STENCIL_MATERIAL
typedef struct NeoGuestStencilMaterialViews {
    NeoGuestBufferRange depth, htile, stencil;
    NeoGuestBufferRange colors[4], dcc[4];
} NeoGuestStencilMaterialViews;

typedef struct NeoGuestStencilMaterialPlanes {
    const uint8_t* linear_z;
    size_t linear_z_bytes;
    const uint8_t* tiled_stencil;
    size_t tiled_stencil_bytes;
    uint8_t* colors[4];
    size_t color_bytes;
} NeoGuestStencilMaterialPlanes;

/* Resolve a checked material dispatch against ordered, initialized attachments.
 * Colors are tightly packed RGBA8 in descriptor order and change together on
 * success. The caller owns guest color/DCC writeback and depth/HTILE decoding. */
int32_t neo_renderer_validate_guest_stencil_material(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestStencilMaterialViews* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_stencil_material(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request, const uint32_t* code,
    size_t code_dwords, NeoGuestCullRead read, void* userdata,
    const NeoGuestStencilMaterialPlanes* planes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS
typedef struct NeoGuestDepthAtlasRequest {
    uint32_t struct_size;
    uint32_t vertex_count;
    uint32_t gs_user_data[9];
} NeoGuestDepthAtlasRequest;

int32_t neo_renderer_validate_guest_depth_atlas(
    const NeoGuestDepthAtlasRequest* request, const uint32_t* gs, size_t gs_dwords,
    const uint32_t* ps, size_t ps_dwords, NeoGuestCullRead read, void* userdata,
    char* error, size_t error_cap);
#ifdef NEO_RENDERER_HAS_GPU_DEPTH_ATLAS_VALIDATION
/* Walks the immutable mesh snapshot on the renderer's AMD device. */
int32_t neo_renderer_validate_guest_depth_atlas_native(
    NeoRenderer* renderer, const NeoGuestDepthAtlasRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, char* error, size_t error_cap);
#endif
/* The complete 32x8 row-major little-endian Z16 plane is updated after the fence. */
int32_t neo_renderer_execute_guest_depth_atlas(
    NeoRenderer* renderer, const NeoGuestDepthAtlasRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, uint8_t* depth, size_t depth_bytes,
    char* error, size_t error_cap);
#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_ATLAS_TABLE
typedef struct NeoGuestDepthAtlasTableRequest {
    uint32_t struct_size;
    uint32_t vertex_count;
    uint32_t gs_user_data[11];
} NeoGuestDepthAtlasTableRequest;

int32_t neo_renderer_validate_guest_depth_atlas_table(
    NeoRenderer* renderer, const NeoGuestDepthAtlasTableRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_depth_atlas_table(
    NeoRenderer* renderer, const NeoGuestDepthAtlasTableRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, uint8_t* depth, size_t depth_bytes,
    char* error, size_t error_cap);
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_COLOR_ATLAS
typedef struct NeoGuestColorAtlasDraw {
    const uint32_t* gs_words;
    uint64_t gs_dwords;
    const uint32_t* ps_words;
    uint64_t ps_dwords;
    const uint8_t* vertex_data;
    uint64_t vertex_bytes;
} NeoGuestColorAtlasDraw;

typedef struct NeoGuestColorAtlasOutput {
    uint8_t* rgba[3];
    uint64_t rgba_sizes[3];
} NeoGuestColorAtlasOutput;

int32_t neo_renderer_validate_guest_color_atlas(
    const NeoGuestColorAtlasDraw* draw, char* error, size_t error_cap);
/* The three disjoint 1320x1320 row-major RGBA8 planes are written after the fence. */
int32_t neo_renderer_execute_guest_color_atlas(
    NeoRenderer* renderer, const NeoGuestColorAtlasDraw* draw,
    const NeoGuestColorAtlasOutput* output, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_FP16_DRAW
typedef struct NeoGuestFp16Draw {
    const uint32_t* gs_words;
    uint64_t gs_dwords;
    const uint32_t* ps_words;
    uint64_t ps_dwords;
    uint64_t ps_global;
    uint64_t ps_local;
} NeoGuestFp16Draw;

int32_t neo_renderer_validate_guest_fp16_draw(
    const NeoGuestFp16Draw* draw, NeoGuestCullRead read, void* userdata,
    char* error, size_t error_cap);
/* Supply the initialized 0x20000-byte tiled physical mip zero. */
int32_t neo_renderer_execute_guest_fp16_draw(
    NeoRenderer* renderer, const NeoGuestFp16Draw* draw, NeoGuestCullRead read,
    void* userdata, uint8_t* guest_mip0, size_t mip0_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_FP16_REDUCE
typedef struct NeoGuestFp16ReducePlan NeoGuestFp16ReducePlan;

/* The checked reader supplies the completed physical mip chain and stable
 * scalar inputs synchronously. On success the caller owns the plan. */
int32_t neo_renderer_prepare_guest_fp16_reduce(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestFp16ReducePlan** plan,
    NeoGuestBufferRange* source, NeoGuestBufferRange* output, char* error, size_t error_cap);
void neo_renderer_destroy_guest_fp16_reduce(NeoGuestFp16ReducePlan* plan);
/* Supply the exact initialized output range returned during preparation.
 * Its untouched records retain their preimage. */
int32_t neo_renderer_execute_guest_fp16_reduce(
    NeoRenderer* renderer, const NeoGuestFp16ReducePlan* plan, uint8_t* output,
    size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_SCENE_LIGHT
typedef struct NeoGuestSceneLightPlan NeoGuestSceneLightPlan;
enum {
    NEO_GUEST_SCENE_READ_ORDINARY = 0,
    NEO_GUEST_SCENE_READ_FP16_REDUCE = 1,
    NEO_GUEST_SCENE_READ_RECIPROCAL = 2,
    NEO_GUEST_SCENE_READ_FP16_IMAGE = 3,
    NEO_GUEST_SCENE_READ_SCENE_LIGHT = 4,
    NEO_GUEST_SCENE_READ_SCENE_VOLUME = 5,
    NEO_GUEST_SCENE_READ_COMPOSITE_MIP0 = 6,
    NEO_GUEST_SCENE_READ_INDIRECT_LIGHTING = 7,
    NEO_GUEST_SCENE_READ_PROCEDURAL = 8,
    NEO_GUEST_SCENE_READ_COMPOSITE_TAIL = 9,
    NEO_GUEST_SCENE_READ_LIGHTING_EXPAND = 10,
};
typedef int32_t (*NeoGuestSceneRead)(void* userdata, uint32_t kind, uint64_t address,
                                    uint8_t* output, size_t size);

/* The reader supplies immutable backing and exact ordered producer ranges.
 * On success the caller owns the plan and receives its initialized output span. */
int32_t neo_renderer_prepare_guest_scene_light(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestSceneLightPlan** plan,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
void neo_renderer_destroy_guest_scene_light(NeoGuestSceneLightPlan* plan);
/* Supply the complete initialized physical output span. Unwritten texels and
 * other mip levels retain their preimage. */
int32_t neo_renderer_execute_guest_scene_light(
    NeoRenderer* renderer, const NeoGuestSceneLightPlan* plan, uint8_t* output,
    size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_STREAM_SKIN
typedef struct NeoGuestStreamSkinPlan NeoGuestStreamSkinPlan;

int32_t neo_renderer_prepare_guest_stream_skin(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestStreamSkinPlan** plan,
    NeoGuestBufferRange* output_range, char* error, size_t error_cap);
void neo_renderer_destroy_guest_stream_skin(NeoGuestStreamSkinPlan* plan);
#ifdef NEO_RENDERER_HAS_GUEST_STREAM_SKIN_RETENTION
/* Counts the live boxed plan and the capacities of its owned allocations.
 * Shared shaders, allocator overhead and execution-time staging are excluded.
 * The caller retains ownership. A null plan returns zero. */
size_t neo_renderer_guest_stream_skin_retained_bytes(const NeoGuestStreamSkinPlan* plan);
#endif
/* Supply the exact initialized guest output span returned during preparation. */
int32_t neo_renderer_execute_guest_stream_skin(
    NeoRenderer* renderer, const NeoGuestStreamSkinPlan* plan,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#ifdef NEO_RENDERER_HAS_GUEST_TERRAIN_SKIN
typedef struct NeoGuestTerrainSkinTextures {
    NeoGuestBufferRange ranges[7];
} NeoGuestTerrainSkinTextures;
/* Terrain plans describe the immutable texture bindings without copying their
 * backing. The caller supplies checked ordered bytes when executing the job. */
int32_t neo_renderer_describe_guest_terrain_skin(
    const NeoGuestStreamSkinPlan* plan, NeoGuestTerrainSkinTextures* textures);
typedef struct NeoGuestTerrainSkinBindings {
    uint32_t count;
    uint32_t reserved;
    NeoGuestTerrainSkinTextures textures;
} NeoGuestTerrainSkinBindings;
/* A checked plan can require zero textures when all vertices take the hidden path. */
int32_t neo_renderer_describe_guest_terrain_skin_bindings(
    const NeoGuestStreamSkinPlan* plan, NeoGuestTerrainSkinBindings* bindings);
int32_t neo_renderer_execute_guest_terrain_skin(
    NeoRenderer* renderer, const NeoGuestStreamSkinPlan* plan, NeoGuestCullRead read, void* userdata,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_PROJECTED_VISIBILITY
typedef struct NeoGuestProjectedVisibilityPlan NeoGuestProjectedVisibilityPlan;

/* The reader synchronously copies each requested range from one ordered guest
 * memory state. The caller owns the plan after successful preparation. */
int32_t neo_renderer_prepare_guest_projected_visibility(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestProjectedVisibilityPlan** plan,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
void neo_renderer_destroy_guest_projected_visibility(NeoGuestProjectedVisibilityPlan* plan);
/* The complete output span is filled after successful fenced execution. */
int32_t neo_renderer_execute_guest_projected_visibility(
    NeoRenderer* renderer, const NeoGuestProjectedVisibilityPlan* plan,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_VOLUME
typedef struct NeoGuestVolumeImageView {
    NeoGuestBufferRange data;
    uint32_t extent[3];
    /* Zero denotes raw buffer storage. A nonzero extent describes a dense index grid. */
    uint32_t format;
    uint32_t srt_offset;
    /* Minimum preceding DMA prefix for an ordered cluster input, zero otherwise. */
    uint32_t required_upload_bytes;
} NeoGuestVolumeImageView;

typedef struct NeoGuestVolumeViews {
    NeoGuestBufferRange scalar;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t requires_before;
    uint32_t reserved;
    NeoGuestVolumeImageView inputs[3];
    NeoGuestVolumeImageView outputs[5];
} NeoGuestVolumeViews;

typedef struct NeoGuestVolumeViewsV2 {
    NeoGuestBufferRange scalar;
    uint32_t input_count;
    uint32_t output_count;
    uint32_t requires_before;
    uint32_t reserved;
    NeoGuestVolumeImageView inputs[5];
    NeoGuestVolumeImageView outputs[5];
} NeoGuestVolumeViewsV2;

typedef struct NeoGuestVolumeOutput {
    uint64_t address;
    uint8_t* bytes;
    size_t size;
} NeoGuestVolumeOutput;

/* Sampled dispatches follow checked immutable bindings through read.
 * Simple seeds receive scalar. Copy and later stages receive ordered volume inputs.
 * When requires_before is set, outputs must contain current physical guest bytes. */
int32_t neo_renderer_validate_guest_volume(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, NeoGuestCullRead read, void* userdata,
    NeoGuestVolumeViews* output, char* error, size_t error_cap);
int32_t neo_renderer_validate_guest_volume_v2(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, NeoGuestCullRead read, void* userdata,
    NeoGuestVolumeViewsV2* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_volume(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* scalar, const NeoGuestReadRange* inputs, size_t input_count,
    NeoGuestCullRead read, void* userdata, const NeoGuestVolumeOutput* outputs, size_t output_count,
    char* error, size_t error_cap);
#ifdef NEO_RENDERER_HAS_GUEST_VOLUME_UPLOAD
typedef struct NeoGuestVolumeUploadViews {
    NeoGuestBufferRange source;
    NeoGuestVolumeImageView destination;
    uint32_t requires_before;
} NeoGuestVolumeUploadViews;

/* The destination T# and source V# are inline in request. controls_view is
 * the separate four-DWORD V# for the checked controls snapshot. */
int32_t neo_renderer_validate_guest_volume_upload(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const uint32_t controls_view[4], const NeoGuestReadRange* controls,
    NeoGuestVolumeUploadViews* output, char* error, size_t error_cap);
/* Supply the current guest destination bytes when requires_before is set. */
int32_t neo_renderer_execute_guest_volume_upload(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request, const uint32_t* code,
    size_t code_dwords, const uint32_t controls_view[4], const NeoGuestReadRange* controls,
    const NeoGuestReadRange* source, const NeoGuestVolumeOutput* output, char* error, size_t error_cap);
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_INDIRECT_POINT
typedef struct NeoGuestIndirectPointRequest {
    uint32_t struct_size;
    /* Stencil reference. Zero for existing profiles, or eight for DFE6/31D8. */
    uint32_t reserved;
    uint64_t arguments_guest_va;
    uint64_t list_guest_va;
    uint64_t list_bytes;
    uint32_t gs_user_data[11];
    uint32_t ps_user_data[2];
} NeoGuestIndirectPointRequest;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT
typedef struct NeoGuestDirectSkinPointRequest {
    uint32_t struct_size;
    /* One through four points, or 34 or 68 with the verified procedural pixel shader. */
    uint32_t vertex_count;
    uint32_t gs_user_data[10];
    uint32_t ps_user_data[2];
} NeoGuestDirectSkinPointRequest;
#endif

typedef struct NeoGuestImageCopyView {
    NeoGuestBufferRange allocation;
    NeoGuestBufferRange mip;
    NeoGuestBufferRange metadata;
    NeoGuestBufferRange mip_metadata;
} NeoGuestImageCopyView;

typedef struct NeoGuestImageCopyRanges {
    NeoGuestImageCopyView source;
    NeoGuestImageCopyView destination;
} NeoGuestImageCopyRanges;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_WORKLIST
typedef struct NeoGuestWorklistViews {
    uint32_t range_count;
    uint32_t reserved;
    /* Checked buffer ranges, including compact windows for packed-grid shaders. */
    NeoGuestBufferRange ranges[4];
} NeoGuestWorklistViews;

typedef struct NeoGuestWorklistBuffer {
    uint64_t address;
    uint8_t* bytes;
    size_t size;
} NeoGuestWorklistBuffer;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_MESH_PREPARE
typedef struct NeoGuestMeshPreparePlan NeoGuestMeshPreparePlan;
typedef enum NeoGuestMeshPrepareStage {
    NEO_GUEST_MESH_REMAP = 1,
    NEO_GUEST_MESH_QUANTIZATION = 2,
    NEO_GUEST_MESH_NORMALS = 3,
} NeoGuestMeshPrepareStage;
typedef enum NeoGuestMeshPrepareReadKind {
    NEO_GUEST_MESH_READ_ORDINARY = 0,
    NEO_GUEST_MESH_READ_REMAP = 1,
    NEO_GUEST_MESH_READ_POSITIONS = 2,
} NeoGuestMeshPrepareReadKind;
typedef struct NeoGuestMeshPrepareInput {
    NeoGuestBufferRange range;
    uint32_t kind;
    uint32_t reserved;
} NeoGuestMeshPrepareInput;
typedef struct NeoGuestMeshPrepareViews {
    NeoGuestBufferRange output;
    uint32_t stage;
    uint32_t input_count;
    NeoGuestMeshPrepareInput inputs[8];
} NeoGuestMeshPrepareViews;

/* Preparation reads the immutable descriptor and scalar roots. The views
 * identify runtime inputs by producer and specify the exact writable output. */
int32_t neo_renderer_prepare_guest_mesh(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestMeshPreparePlan** plan,
    NeoGuestMeshPrepareViews* views, char* error, size_t error_cap);
void neo_renderer_destroy_guest_mesh(NeoGuestMeshPreparePlan* plan);
/* The reader supplies the ordered inputs. The output starts with the original
 * checked backing and is updated only after successful native replay. */
int32_t neo_renderer_execute_guest_mesh(
    NeoRenderer* renderer, const NeoGuestMeshPreparePlan* plan,
    NeoGuestSceneRead read, void* userdata, const NeoGuestWorklistBuffer* output,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_SCENE_VOLUME
typedef struct NeoGuestSceneVolumePlan NeoGuestSceneVolumePlan;
typedef struct NeoGuestSceneVolumeViews {
    uint32_t count;
    uint32_t reserved;
    NeoGuestBufferRange outputs[2];
} NeoGuestSceneVolumeViews;

/* Returns initialized physical output spans in shader binding order. The
 * synchronous reader supplies current inputs at their ordered guest addresses. */
int32_t neo_renderer_prepare_guest_scene_volume(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestSceneVolumePlan** plan,
    NeoGuestSceneVolumeViews* views, char* error, size_t error_cap);
void neo_renderer_destroy_guest_scene_volume(NeoGuestSceneVolumePlan* plan);
/* Output buffers must match the prepared spans and be host-disjoint. They are
 * updated together after the native result and guards validate. */
int32_t neo_renderer_execute_guest_scene_volume(
    NeoRenderer* renderer, const NeoGuestSceneVolumePlan* plan,
    const NeoGuestWorklistBuffer* outputs, size_t count, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_VISIBILITY
enum {
    NEO_GUEST_VISIBILITY_READ_ORDINARY = 0,
    NEO_GUEST_VISIBILITY_READ_INITIALIZED_ARGUMENTS = 1,
    NEO_GUEST_VISIBILITY_READ_INITIALIZED_COUNTS = 2,
    NEO_GUEST_VISIBILITY_READ_DEPTH_PYRAMID = 3,
    NEO_GUEST_VISIBILITY_READ_APPEND_LIST = 4,
    NEO_GUEST_VISIBILITY_READ_ARENA_STATE = 5,
    NEO_GUEST_VISIBILITY_READ_FEEDBACK_STATE = 6,
    NEO_GUEST_VISIBILITY_READ_INDIRECT_COMPACT_STATE = 7,
};
typedef struct NeoGuestVisibilityPlan NeoGuestVisibilityPlan;
typedef struct NeoGuestVisibilityOutput NeoGuestVisibilityOutput;
typedef struct NeoGuestVisibilityViews {
    /* Only ranges used by the selected shader endpoint are populated. */
    NeoGuestBufferRange arguments;
    NeoGuestBufferRange count_plane;
    NeoGuestBufferRange append_list;
    size_t writable_count;
} NeoGuestVisibilityViews;
typedef struct NeoGuestVisibilityResult {
    /* Append shaders produce indirect groups. Other shaders leave these words zero. */
    uint32_t indirect_groups[3];
    uint32_t reserved;
    size_t write_count;
} NeoGuestVisibilityResult;
typedef struct NeoGuestVisibilityWrite {
    NeoGuestBufferRange range;
    const uint8_t* data;
} NeoGuestVisibilityWrite;

/* Prepare from the already ordered guest state and describe the writable
 * ranges before submitting. The renderer does not publish guest writes. */
#define NEO_RENDERER_HAS_GUEST_BB3B 1
/* BB3B takes all launch and register values from the original packet with zero starts.
 * Read ordinary inputs and arena preimages before executing the planned writes. */
int32_t neo_renderer_prepare_guest_bb3b(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
#define NEO_RENDERER_HAS_GUEST_HDR_DISPATCH_ARGS 1

enum {
    NEO_GUEST_HDR_DISPATCH_ARGS_INITIAL = 0,
    NEO_GUEST_HDR_DISPATCH_ARGS_FOLLOWUP = 1,
};
/* Read the authenticated local bindings, current retired counts and complete arguments preimage.
 * Range queries and execution return arguments first, then counts only for the initial stage. */
int32_t neo_renderer_prepare_guest_hdr_dispatch_args(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords, uint32_t stage,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
#define NEO_RENDERER_HAS_GUEST_HDR_PACK 1
/* Read exact immutable bindings, a retired append list, current counts and the destination preimage.
 * The visibility plan publishes one complete packed view after native execution. */
int32_t neo_renderer_prepare_guest_hdr_pack(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_bfe7(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_bfe7_after_append(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    uint32_t first_record, NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_9647_after_append(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    uint32_t first_record, NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_2a1b(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_2a1b_after_append(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    uint32_t first_record, NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_292f(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_691b(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_d772(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_prepare_guest_visibility_70f0(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
typedef struct NeoGuestVisibilityAllocator {
    uint64_t counts_guest_va;
    const uint8_t* counts_before;
    size_t counts_bytes;
    uint32_t cursor_before;
    uint32_t cursor_after;
} NeoGuestVisibilityAllocator;
enum {
    NEO_GUEST_VISIBILITY_6D9F_ATOMIC_COUNT = 0,
    NEO_GUEST_VISIBILITY_6D9F_COMPACT_ENTRIES = 1
};
/* The count plane and cursor pair come from the allocation preceding this list. */
int32_t neo_renderer_prepare_guest_visibility_6d9f(
    const NeoGuestImageOpRequest* request, const uint32_t* shader, size_t shader_dwords,
    uint64_t arguments_guest_va, const NeoGuestVisibilityAllocator* allocator,
    NeoGuestSceneRead read, void* userdata, NeoGuestVisibilityPlan** plan,
    NeoGuestVisibilityViews* views, char* error, size_t error_cap);
int32_t neo_renderer_guest_visibility_6d9f_region(
    const NeoGuestVisibilityPlan* plan, size_t index, NeoGuestBufferRange* range, uint32_t* kind);
int32_t neo_renderer_guest_visibility_range(
    const NeoGuestVisibilityPlan* plan, size_t index, NeoGuestBufferRange* range);
void neo_renderer_destroy_guest_visibility_plan(NeoGuestVisibilityPlan* plan);
int32_t neo_renderer_execute_guest_visibility(
    NeoRenderer* renderer, const NeoGuestVisibilityPlan* plan, NeoGuestVisibilityOutput** output,
    NeoGuestVisibilityResult* result, char* error, size_t error_cap);
/* The returned data is borrowed until this output is destroyed. */
int32_t neo_renderer_guest_visibility_write(
    const NeoGuestVisibilityOutput* output, size_t index, NeoGuestVisibilityWrite* write);
#define NEO_RENDERER_HAS_GUEST_VISIBILITY_INDEXED_RECEIPTS 1
typedef struct NeoGuestVisibilityIndexedReceipt {
    uint64_t instance_word_va;
    NeoGuestBufferRange remap;
    uint32_t instances;
    uint32_t reserved;
} NeoGuestVisibilityIndexedReceipt;
/* Both ranges belong to one verified native producer. The caller still needs
 * to prove their latest-writer ownership when committing the queue. */
size_t neo_renderer_guest_visibility_indexed_receipt_count(const NeoGuestVisibilityOutput* output);
int32_t neo_renderer_guest_visibility_indexed_receipt(
    const NeoGuestVisibilityOutput* output, size_t index, NeoGuestVisibilityIndexedReceipt* receipt);
void neo_renderer_destroy_guest_visibility_output(NeoGuestVisibilityOutput* output);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_SCENE_INDIRECT
typedef struct NeoGuestSceneIndirectPlan NeoGuestSceneIndirectPlan;
typedef enum NeoGuestSceneIndirectReadKind {
    NEO_GUEST_INDIRECT_READ_ORDINARY = 0,
    NEO_GUEST_INDIRECT_READ_D559 = 1,
    NEO_GUEST_INDIRECT_READ_WORKLIST = 2,
    NEO_GUEST_INDIRECT_READ_RECIPROCAL = 3,
} NeoGuestSceneIndirectReadKind;

/* The two requests are in guest packet order and contain checked current
 * indirect group counts. Preparation reads only authoritative guest inputs. */
int32_t neo_renderer_prepare_guest_scene_indirect(
    const NeoGuestImageOpRequest requests[2], const uint32_t* first_shader, size_t first_dwords,
    const uint32_t* second_shader, size_t second_dwords, NeoGuestSceneRead read, void* userdata,
    NeoGuestSceneIndirectPlan** plan, NeoGuestBufferRange* output_range, char* error, size_t error_cap);
void neo_renderer_destroy_guest_scene_indirect(NeoGuestSceneIndirectPlan* plan);
/* Runs both dispatches in order and publishes their shared physical image
 * only after successful, guarded readback. */
int32_t neo_renderer_execute_guest_scene_indirect(
    NeoRenderer* renderer, const NeoGuestSceneIndirectPlan* plan,
    const NeoGuestWorklistBuffer* output, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_ATLAS_COPY
typedef struct NeoGuestAtlasCopyViews {
    NeoGuestBufferRange source;
    NeoGuestBufferRange destination;
    /* Destination pixel coordinates of the 128 by 128 update. */
    uint32_t origin[2];
} NeoGuestAtlasCopyViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DOWNSAMPLE
typedef struct NeoGuestMipView {
    uint32_t level;
    uint32_t side;
    NeoGuestBufferRange data;
    /* A zero range indicates there is no separate DCC storage for this mip. */
    NeoGuestBufferRange metadata;
} NeoGuestMipView;

#ifdef NEO_RENDERER_HAS_GUEST_MATERIAL
enum {
    NEO_GUEST_MATERIAL_MAX_TEXTURES = 20,
    NEO_GUEST_MATERIAL_TEXTURE_RAW = 1,
    NEO_GUEST_MATERIAL_TEXTURE_ORDERED_RGBA8 = 2,
};

typedef struct NeoGuestMaterialTexture {
    uint32_t slot;
    uint32_t kind;
    NeoGuestReadRange source;
} NeoGuestMaterialTexture;

typedef struct NeoGuestMaterialView {
    uint32_t slot;
    uint32_t kind;
    uint64_t descriptor_address;
    uint64_t color_allocation;
    uint64_t metadata_allocation;
    NeoGuestMipView mip;
} NeoGuestMaterialView;

typedef struct NeoGuestMaterialViews {
    uint32_t count;
    uint32_t reserved;
    NeoGuestMaterialView views[NEO_GUEST_MATERIAL_MAX_TEXTURES];
} NeoGuestMaterialViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLUR
typedef struct NeoGuestBlurRequest {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t ps_srt;
} NeoGuestBlurRequest;

typedef struct NeoGuestBlurInput {
    uint64_t color_allocation;
    uint64_t metadata_allocation;
    NeoGuestMipView mip;
} NeoGuestBlurInput;
#endif

typedef struct NeoGuestDownsampleViews {
    NeoGuestBufferRange color_allocation;
    NeoGuestBufferRange metadata_allocation;
    NeoGuestMipView source;
    uint32_t output_count;
    uint32_t reserved;
    NeoGuestMipView outputs[4];
} NeoGuestDownsampleViews;

typedef struct NeoGuestMipWriteRange {
    uint32_t level;
    uint32_t reserved;
    uint64_t address;
    uint8_t* bytes;
    size_t size;
} NeoGuestMipWriteRange;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLOCK_ENCODE
typedef struct NeoGuestBlockEncodeViews {
    NeoGuestBufferRange source;
    NeoGuestBufferRange source_mip;
    NeoGuestBufferRange source_metadata;
    NeoGuestBufferRange output;
    NeoGuestBufferRange output_mip;
    uint32_t source_level;
    uint32_t source_side;
    uint32_t output_level;
    uint32_t output_side;
} NeoGuestBlockEncodeViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_STENCIL_FILTER
typedef struct NeoGuestStencilFilterRanges {
    NeoGuestBufferRange stencil;
    NeoGuestImageCopyView color;
} NeoGuestStencilFilterRanges;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLOCK_COPY
typedef struct NeoGuestBlockMipView {
    NeoGuestBufferRange allocation;
    NeoGuestBufferRange mip;
    uint32_t level;
    uint32_t side;
    uint32_t shared_tail;
    uint32_t reserved;
} NeoGuestBlockMipView;

typedef struct NeoGuestBlockCopyViews {
    NeoGuestBlockMipView source;
    NeoGuestBlockMipView destination;
} NeoGuestBlockCopyViews;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_ATLAS_STAMP
typedef struct NeoGuestAtlasStampCopy {
    NeoGuestImageOpRequest request;
    NeoGuestReadRange srt;
} NeoGuestAtlasStampCopy;

typedef struct NeoGuestAtlasStampViews {
    NeoGuestBufferRange source;
    NeoGuestBufferRange destination;
} NeoGuestAtlasStampViews;

/* Supply all 484 original dispatches and their 64-byte SRT snapshots. */
int32_t neo_renderer_validate_guest_atlas_stamp(
    const NeoGuestAtlasStampCopy* copies, size_t copy_count,
    const uint32_t* code, size_t code_dwords, NeoGuestAtlasStampViews* views,
    char* error, size_t error_cap);
/* Keep the complete source allocation and initialized destination disjoint.
 * The destination and its padding are published only after the native fence. */
int32_t neo_renderer_execute_guest_atlas_stamp(
    NeoRenderer* renderer, const NeoGuestAtlasStampCopy* copies, size_t copy_count,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* source_tiled,
    uint8_t* destination_tiled, size_t destination_bytes, char* error, size_t error_cap);
#endif

uint32_t neo_renderer_abi_version(void);

/* Diagnostic only: attach subsequent native trace events to this frame ID.
 * Zero means no frame. This never changes scheduling or submission. */
void neo_renderer_set_trace_frame(uint64_t frame_id);

/* Lets draws into caller images that are whole pages return while the GPU still runs
 * them, so the caller can prepare its next draw meanwhile. A caller that enables this must
 * call neo_renderer_settle before its own code reads, writes, frees or reuses any image or
 * sampled image it passed to a draw. Calls into this library settle by themselves where they
 * need to. Off by default. */
int32_t neo_renderer_set_deferred_draws(const NeoRenderer* renderer, uint32_t enabled);

/* Waits for every draw that returned early and reports the first failure among them since
 * the previous call. Afterwards the caller's images hold what the draws produced. */
int32_t neo_renderer_settle(const NeoRenderer* renderer, char* error, size_t error_cap);

/* Set config.struct_size to sizeof(NeoRendererConfig) and config.abi_version to
 * NEO_RENDERER_ABI_VERSION. On failure, *out is NULL. The caller owns a successful
 * handle and must close it after all operations finish. Serialize calls per handle.
 * Output buffers must be valid and disjoint. An error message is NUL-terminated if
 * error_cap is nonzero. Use NULL with zero capacity to omit the message. */
int32_t neo_renderer_open(const NeoRendererConfig* config, NeoRenderer** out,
                          char* error, size_t error_cap);

/* Releases a live handle. Passing NULL is allowed. */
void neo_renderer_close(NeoRenderer* renderer);

/* Verifies an offscreen hardware-rasterized indexed draw and a built-in Neo compute
 * kernel against their expected pixels. The caller supplies at least width * height * 4
 * writable bytes. On success, receives the compute kernel's 64x64 tightly packed
 * top-down RGBA8 image. Both diagnostics use fixed inputs. */
int32_t neo_renderer_smoke(NeoRenderer* renderer, uint8_t* rgba8, size_t rgba8_size,
                           char* error, size_t error_cap);

/* Runs the bounded guest compute fixture. Set request.struct_size to
 * sizeof(NeoGuestComputeRequest). Sizes are in 32-bit words. Output capacity must
 * cover the result, and any extra words remain untouched. Invalid or unsupported
 * inputs return NEO_RENDERER_INVALID_ARGUMENT. Buffers must be valid and disjoint.
 * Inputs must remain stable during the call. Output is written only on success. */
int32_t neo_renderer_execute_guest_compute(NeoRenderer* renderer,
                                           const NeoGuestComputeRequest* request,
                                           const uint32_t* code, size_t code_dwords,
                                           uint32_t* output, size_t output_dwords,
                                           char* error, size_t error_cap);

/* Executes the currently supported guest NGG draw on the graphics ring. Shader
 * sizes are in 32-bit words. Guest vertex data and target capacity are in bytes.
 * A successful fenced readback contains tightly packed top-down RGBA8.
 * Renderer calls and buffers follow the compute entry point's ownership rules. */
int32_t neo_renderer_execute_guest_draw(NeoRenderer* renderer,
                                        const NeoGuestDrawRequest* request,
                                        const uint32_t* gs, size_t gs_dwords,
                                        const uint32_t* ps, size_t ps_dwords,
                                        const uint8_t* vertex, size_t vertex_bytes,
                                        uint8_t* rgba8, size_t rgba8_size,
                                        char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_RAW_COLOR_CLEAR
/* Checks the measured startup triangle and reports the full required tiled allocation.
 * The caller validates the opaque raster and a single-level, uncompressed R_X_64KB
 * attachment. Supported CB_COLOR0_INFO/extent pairs are 0x8004 at 64x64,
 * 0x40714 at 512x512, and 0x800c at 2048x2048. Pipe-bank XOR must be zero.
 * Execute receives the initialized guest allocation and preserves its padding.
 * Output is published only after verified native readback. Spans must be disjoint. */
int32_t neo_renderer_validate_guest_raw_color_clear(
    const NeoGuestDrawRequest* request, uint32_t color_info, uint32_t pipe_bank_xor,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const uint8_t* vertex, size_t vertex_bytes, size_t* guest_bytes, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_raw_color_clear(
    NeoRenderer* renderer, const NeoGuestDrawRequest* request, uint32_t color_info, uint32_t pipe_bank_xor,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const uint8_t* vertex, size_t vertex_bytes, uint8_t* guest_tiled, size_t guest_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_ALPHA8
#define NEO_GUEST_ALPHA8_SOURCE_OVER 1u

/* The caller validates the ordered, uncompressed 3840x2160 Alpha8 target
 * and the raster state for each shader pair. Execute receives exactly
 * 8,294,400 initialized top-down Alpha8 bytes. Successful fenced readback
 * replaces the plane. Input, image and error spans must be disjoint. */
int32_t neo_renderer_validate_guest_alpha8_triangle(
    const NeoGuestDrawRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const uint8_t* vertex, size_t vertex_size, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_alpha8_triangle(
    NeoRenderer* renderer, const NeoGuestDrawRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const uint8_t* vertex, size_t vertex_size, uint8_t* alpha, size_t alpha_size,
    char* error, size_t error_cap);

/* Indexed Alpha8 uses six U16 indices. Set request.reserved to zero for
 * replacement or NEO_GUEST_ALPHA8_SOURCE_OVER for the verified blend state. */
int32_t neo_renderer_validate_guest_alpha8_indexed(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_alpha8_indexed(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, uint8_t* alpha, size_t alpha_size,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_PROCEDURAL
/* Supply the original 16-byte GS V# and the 36 bytes at its buffer base + 0x10.
 * The caller validates the guest raster state and color attachment against the
 * returned target before executing the draw. */
int32_t neo_renderer_validate_guest_procedural(
    const NeoGuestProceduralRequest* request, const uint32_t* gs, size_t gs_dwords,
    const uint32_t* ps, size_t ps_dwords, const NeoGuestReadRange* vsharp,
    const NeoGuestReadRange* parameters, NeoGuestProceduralTarget* target,
    char* error, size_t error_cap);

/* Supply initialized guest R_X_64KB storage of the validated tiled size.
 * Only texel bytes are updated, after successful native fenced readback.
 * Shader, parameter, output and error spans must be disjoint. */
int32_t neo_renderer_execute_guest_procedural(
    NeoRenderer* renderer, const NeoGuestProceduralRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* vsharp, const NeoGuestReadRange* parameters,
    uint8_t* tiled, size_t tiled_bytes, char* error, size_t error_cap);

/* Repack tight pixels from a validated procedural target into initialized
 * guest storage, preserving padding. The two byte spans must be disjoint. */
int32_t neo_renderer_tile_guest_procedural_color(
    const NeoGuestProceduralTarget* target, uint32_t pipe_bank_xor,
    const uint8_t* tight, size_t tight_bytes, uint8_t* tiled, size_t tiled_bytes,
    char* error, size_t error_cap);
#endif

/* The ranges supply resource bytes at the addresses used by the guest shaders.
 * RGBA8 is initialized with the previous color contents and is replaced only
 * after the fenced rectangle draw completes. The target is top-down. */
int32_t neo_renderer_execute_guest_rectangle(
    NeoRenderer* renderer, const NeoGuestRectangleRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_ALPHA_RECTANGLE
/* The exact 3840x2160 two-texture rectangle requires reserved=0 (back-face
 * culling). textures[0] and textures[1] contain the complete raw BC3 backings
 * selected by the inline descriptors at offsets 0x00 and 0x20 of the PS root. */
int32_t neo_renderer_validate_guest_alpha_rectangle(
    const NeoGuestRectangleRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestReadRange* textures, char* error, size_t error_cap);

/* RGBA8 contains initialized, tightly packed target pixels. The image is
 * updated only after fence completion and must be disjoint from other spans. */
int32_t neo_renderer_execute_guest_alpha_rectangle(
    NeoRenderer* renderer, const NeoGuestRectangleRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestReadRange* textures, uint8_t* rgba8, size_t rgba8_size,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_RECTANGLE
/* Checks the measured six-vertex, 2560x1440 rectangle and its complete shader
 * data closure. The request requires reserved=0. The caller checks guest DB
 * and CB state and resolves compression before execution. */
int32_t neo_renderer_validate_guest_depth_rectangle(
    const NeoGuestRectangleRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    char* error, size_t error_cap);

/* Complete top-down logical input planes. RG16_FLOAT and D32_FLOAT each take
 * 14,745,600 bytes, and read-only S8 takes 3,686,400. Both writable planes
 * are updated only after a successful fence. Outputs and error must be
 * disjoint from the inputs and each other. */
int32_t neo_renderer_execute_guest_depth_rectangle(
    NeoRenderer* renderer, const NeoGuestRectangleRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* rg16f, size_t rg16f_size, uint8_t* z32, size_t z32_size,
    const uint8_t* s8, size_t s8_size, char* error, size_t error_cap);
#endif

/* Composites the checked sampled color target over the previous RGBA8 contents.
 * Both images are tightly packed and must be disjoint. */
int32_t neo_renderer_execute_guest_composite(
    NeoRenderer* renderer, const NeoGuestCompositeRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const uint8_t* sampled_rgba, size_t sampled_bytes,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

/* Checks the packed U16 index input and the resources read by the indexed shaders. */
int32_t neo_renderer_validate_guest_indexed(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, char* error, size_t error_cap);

/* Draws the supported indexed NGG program into initialized, tightly packed RGBA8.
 * The caller's image is replaced only after the draw's fence completes. */
int32_t neo_renderer_execute_guest_indexed(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_NAVIGATION
/* The caller validates the raster state and supplies the ordered resolved
 * Alpha8 plane (8,294,400 tight bytes) at its original guest allocation base.
 * Validation permits null ordered_alpha.bytes with exact address and size.
 * The dual-texture pair additionally requires the static 2048x2048 Alpha8
 * backing. Set static_alpha to zero for the transform-table pair.
 * Execute supplies 33,177,600 initialized RGBA8 bytes and updates the plane
 * only after the native draw completes. Buffers follow the ownership rules
 * of the indexed draw entry point. */
int32_t neo_renderer_validate_guest_navigation(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestNavigationInputs* inputs, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_navigation(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestNavigationInputs* inputs, uint8_t* rgba, size_t rgba_bytes,
    char* error, size_t error_cap);
#endif

/* Validates indexed geometry, the guest sampler, and the complete sampled texture backing. */
int32_t neo_renderer_validate_guest_indexed_textured(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedTextureInputs* texture, char* error, size_t error_cap);

/* Blends the textured indexed draw into initialized RGBA8 after a successful native fence. */
int32_t neo_renderer_execute_guest_indexed_textured(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedTextureInputs* texture,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

/* Admit the known stencil-only point mesh. Supply complete SRT, frame, material,
 * mesh and packed vertex spans from the ordered guest draw. The caller validates
 * the matching fixed-function stencil state and absence of active shader queries. */
int32_t neo_renderer_validate_guest_stencil_mesh(
    const NeoGuestStencilMeshRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, char* error, size_t error_cap);

/* Updates initialized, uncompressed, single-sample guest S8 after a successful
 * native fence. Supply 4 MiB for 92 points or 64 KiB for 23, 52 or 130 points.
 * The caller owns guest publication and ordering.
 * All pointers follow the renderer's serialized, stable, disjoint buffer contract. */
int32_t neo_renderer_execute_guest_stencil_mesh(
    NeoRenderer* renderer, const NeoGuestStencilMeshRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* guest_tiled_stencil, size_t size, char* error, size_t error_cap);

/* The same point-mesh contract with an explicit front-face stencil write mask.
 * Legacy calls use mask 2. Mask 1 is supported for the 130-point, 256x256 profile.
 * The caller checks the exact captured DB_STENCILREFMASK before selecting a mask. */
int32_t neo_renderer_validate_guest_stencil_mesh_with_mask(
    const NeoGuestStencilMeshRequest* request, uint32_t stencil_write_mask,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, char* error, size_t error_cap);

int32_t neo_renderer_execute_guest_stencil_mesh_with_mask(
    NeoRenderer* renderer, const NeoGuestStencilMeshRequest* request, uint32_t stencil_write_mask,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* guest_tiled_stencil, size_t size, char* error, size_t error_cap);

/* Check a square stencil mesh against the explicit attachment side and frame
 * extent. The 130-point profile supports 256x256, 1024x1024 and 2048x2048,
 * with mask 1 required for the two larger sizes. Supply side*side initialized
 * bytes at execution. Legacy calls keep their defaults. */
int32_t neo_renderer_validate_guest_stencil_mesh_for_side(
    const NeoGuestStencilMeshRequest* request, uint32_t side, uint32_t stencil_write_mask,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, char* error, size_t error_cap);

int32_t neo_renderer_execute_guest_stencil_mesh_for_side(
    NeoRenderer* renderer, const NeoGuestStencilMeshRequest* request, uint32_t side, uint32_t stencil_write_mask,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    uint8_t* guest_tiled_stencil, size_t size, char* error, size_t error_cap);

/* Set mesh.struct_size to sizeof(NeoGuestMeshColorRequest). Supply the full mesh
 * ranges, both PS global V#s, the complete sampler table, and the original T# at
 * each selected 32-byte texture-table slot. Supply each selected slot once.
 * Validation allows NULL bytes for an ordered future resolved RGBA8 producer.
 * The caller checks the exact sRGB color and disabled-depth/stencil state.
 * Supply 2048x2048 RGBA8 for 92 points or 256x256 RGBA8 for 23, 52 or 130 points. */
int32_t neo_renderer_validate_guest_mesh_color(
    const NeoGuestMeshColorRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMeshColorTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

/* Updates a tightly packed sRGB RGBA8 target after a successful native fence.
 * Pass complete data from each checked texture source. */
int32_t neo_renderer_execute_guest_mesh_color(
    NeoRenderer* renderer, const NeoGuestMeshColorRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMeshColorTexture* textures, size_t texture_count,
    uint8_t* rgba, size_t rgba_size, char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_INDEXED_VANITY
/* Supplies original bounded index/scalar/vertex data and the complete raw
 * texture backing. Use a zero noise span for non-dithered programs. */
int32_t neo_renderer_validate_guest_indexed_vanity(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedVanityInputs* inputs, char* error, size_t error_cap);

/* Execute against an initialized, tightly packed top-down 3840x2160 RGBA8
 * attachment. The image and error storage must be disjoint from the inputs. */
int32_t neo_renderer_execute_guest_indexed_vanity(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedVanityInputs* inputs, uint8_t* rgba, size_t rgba_size,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_INDEXED_VANITY_ALPHA8
/* The two measured dithered shader pairs with exactly six U16 indices use the checked
 * source-over A8 raster state. Execute takes 8,294,400 initialized A8
 * bytes in scanline order and publishes readback only after completion.
 * The caller validates the guest attachment and raster registers. */
int32_t neo_renderer_validate_guest_indexed_vanity_alpha8(
    const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedVanityInputs* inputs, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_indexed_vanity_alpha8(
    NeoRenderer* renderer, const NeoGuestIndexedRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestIndexedVanityInputs* inputs,
    uint8_t* alpha, size_t alpha_size, char* error, size_t error_cap);
#endif

/* Uses an explicit checked square extent. Supports the legacy point-count/side
 * pairs plus 130 points at 1024x1024 or 2048x2048. The captured frame must match side. */
int32_t neo_renderer_validate_guest_mesh_color_for_side(
    const NeoGuestMeshColorRequest* request, uint32_t side,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMeshColorTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

int32_t neo_renderer_execute_guest_mesh_color_for_side(
    NeoRenderer* renderer, const NeoGuestMeshColorRequest* request, uint32_t side,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMeshColorTexture* textures, size_t texture_count,
    uint8_t* rgba, size_t rgba_size, char* error, size_t error_cap);

#if defined(NEO_RENDERER_HAS_GUEST_MRT)
/* Reports every reachable T# and its source range when the descriptor was
 * supplied. Before T# capture, that entry's source is zero. Supply the audited
 * global root, SRT and frame, and the material and sampler tables when active.
 * Texture sets larger than NEO_GUEST_MRT_MAX_TEXTURES require the extended form. */
int32_t neo_renderer_describe_guest_mrt(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMrtViews* output,
    char* error, size_t error_cap);

int32_t neo_renderer_describe_guest_mrt_extended(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMrtViewsExtended* output,
    char* error, size_t error_cap);

/* The live renderer selects active layered material slots on the GPU. */
int32_t neo_renderer_describe_guest_mrt_extended_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMrtViewsExtended* output,
    char* error, size_t error_cap);

/* Validates the audited fullscreen pair and its reachable resources.
 * Supply each selected original T# in ranges and one checked original guest
 * texture backing per distinct selected slot. Both reserved fields must be zero. */
int32_t neo_renderer_validate_guest_mrt(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMrtTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

int32_t neo_renderer_validate_guest_mrt_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMrtTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

/* Supply exactly 786432 initialized, tightly packed RGBA8 bytes in MRT0, MRT1,
 * MRT2 plane order, each 256x256 pixels. MRT0 is sRGB and MRT1/2 are UNORM.
 * The three planes are replaced together after successful fenced readback. */
int32_t neo_renderer_execute_guest_mrt(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMrtTexture* textures, size_t texture_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_MATERIAL
/* Discovers the exact selected T# addresses. Add their original 32-byte
 * snapshots to describe backing ranges. Kind zero indicates a missing T#.
 * For raw textures, mip.data describes the required captured tiled prefix.
 * For ordered RGBA8, mip describes the physical color/DCC subresources. */
int32_t neo_renderer_describe_guest_material(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMaterialViews* output,
    char* error, size_t error_cap);

/* Supply the original T# for each selected view and exactly one source per view.
 * For ordered RGBA8, source.address and source.size must match mip.data. Only
 * validation permits a NULL source.bytes for an ordered producer. */
int32_t neo_renderer_validate_guest_material(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GPU_MATERIAL_SELECTION
/* Native singleton discovery and validation select active material slots on the
 * renderer's AMD device. Serialize calls made with the same renderer. */
int32_t neo_renderer_describe_guest_material_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMaterialViews* output,
    char* error, size_t error_cap);

int32_t neo_renderer_validate_guest_material_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    char* error, size_t error_cap);
#endif

/* Provide all raw and ordered texture bytes and one initialized, tightly packed
 * sRGB-encoded RGBA8 output matching the frame extent (256x256 or 2048x2048).
 * Output updates after fencing. */
int32_t neo_renderer_execute_guest_material(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

/* The captured two-target material draw uses the same texture source contract.
 * The shader maps dense exports MRT0/MRT1 to guest CB0/CB2. Supply initialized,
 * tightly packed 256x256 RGBA8 planes in CB0 sRGB, then CB2 UNORM order.
 * Both outputs are replaced together after successful fenced readback. */
int32_t neo_renderer_describe_guest_material_mrt2(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMaterialViews* output,
    char* error, size_t error_cap);

int32_t neo_renderer_validate_guest_material_mrt2(
    const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GPU_MATERIAL_MRT2_SELECTION
/* Native MRT2 discovery and validation select active material slots on the
 * renderer's AMD device. Serialize calls made with the same renderer. */
int32_t neo_renderer_describe_guest_material_mrt2_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestMaterialViews* output,
    char* error, size_t error_cap);

int32_t neo_renderer_validate_guest_material_mrt2_native(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    char* error, size_t error_cap);
#endif

int32_t neo_renderer_execute_guest_material_mrt2(
    NeoRenderer* renderer, const NeoGuestMrtRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestMaterialTexture* textures, size_t texture_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLUR
/* Validates the measured blur shader and checked 0x38-byte PS SRT, 0x7c-byte
 * scalar block, and reachable weight table. Reports the required ordered source mip. */
int32_t neo_renderer_validate_guest_blur(
    const NeoGuestBlurRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, NeoGuestBlurInput* input,
    char* error, size_t error_cap);

/* Source address must equal the validated mip.data.address. Both source and
 * destination hold tight 256x256 sRGB RGBA8. The destination is replaced after
 * successful fenced readback. */
int32_t neo_renderer_execute_guest_blur(
    NeoRenderer* renderer, const NeoGuestBlurRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count, const NeoGuestReadRange* source_rgba8,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);
#endif

/* Validates the four-vertex strip and its texture layout. For a resolved texture
 * produced earlier in the queue, bytes may be NULL during validation. */
int32_t neo_renderer_validate_guest_strip(
    const NeoGuestStripRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestStripTexture* textures, size_t texture_count, char* error, size_t error_cap);

/* Draws the strip into initialized RGBA8. All texture inputs must be present.
 * The caller's image is replaced only after the draw's fence completes. */
int32_t neo_renderer_execute_guest_strip(
    NeoRenderer* renderer, const NeoGuestStripRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    const NeoGuestReadRange* ranges, size_t range_count,
    const NeoGuestStripTexture* textures, size_t texture_count,
    uint8_t* rgba8, size_t rgba8_size, char* error, size_t error_cap);

/* Executes the supported guest color LUT shader. Output is returned in guest
 * texture layout with its inactive texels and padding preserved. */
int32_t neo_renderer_execute_guest_lut(
    NeoRenderer* renderer, const NeoGuestLutRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestLutInputs* inputs,
    uint8_t* output, size_t output_size, char* error, size_t error_cap);

/* Checks shader identity, compute configuration and guest resource layout. */
int32_t neo_renderer_validate_guest_lut(
    const NeoGuestLutRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestLutInputs* inputs, char* error, size_t error_cap);

/* Validates and executes the supported one-dimensional lookup-table dispatch.
 * The fenced output includes the unchanged guest suffix and padding. */
int32_t neo_renderer_validate_guest_curve(
    const NeoGuestLutRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestCurveInputs* inputs, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_curve(
    NeoRenderer* renderer, const NeoGuestLutRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestCurveInputs* inputs,
    uint8_t* output, size_t output_size, char* error, size_t error_cap);

/* The DCC initialization profile requires a wholly writable buffer descriptor. */
int32_t neo_renderer_validate_guest_dcc_init(
    const NeoGuestDccInitRequest* request, const uint32_t* code, size_t code_dwords,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_dcc_init(
    NeoRenderer* renderer, const NeoGuestDccInitRequest* request,
    const uint32_t* code, size_t code_dwords, uint8_t* output, size_t output_size,
    char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_BUFFER_OPS
/* Validates the guest HTILE range and executes over a private snapshot.
 * On success, storage contains the updated snapshot of the validated range. */
int32_t neo_renderer_validate_guest_htile_update(
    const NeoGuestDccInitRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_htile_update(
    NeoRenderer* renderer, const NeoGuestDccInitRequest* request,
    const uint32_t* code, size_t code_dwords, uint8_t* storage, size_t storage_bytes,
    char* error, size_t error_cap);

/* The validated range covers every record. On successful execution, write
 * the little-endian dword value to guest_va + i * stride_bytes for 0 <= i < count. */
int32_t neo_renderer_validate_guest_sparse_clear(
    const NeoGuestDccInitRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_sparse_clear(
    NeoRenderer* renderer, const NeoGuestDccInitRequest* request,
    const uint32_t* code, size_t code_dwords, NeoGuestSparseClearOutput* output,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BUFFER_FILL
/* Checks both inline descriptors and returns the source DWORD and written range.
 * The caller supplies an ordered source snapshot for execution. */
int32_t neo_renderer_validate_guest_buffer_fill(
    const NeoGuestDccInitRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* source, NeoGuestBufferRange* destination, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_buffer_fill(
    NeoRenderer* renderer, const NeoGuestDccInitRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* source,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_HDR_RECT_ARGS
/* Validates the original B226 read windows and the 120 raw indirect draw records.
 * Execution returns the fenced writeback. The caller owns publication and ordering. */
int32_t neo_renderer_validate_guest_hdr_rect_args(
    const NeoGuestDccInitRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* child_pointer, const NeoGuestReadRange* child_scalars,
    const NeoGuestReadRange* destination_view, NeoGuestBufferRange* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_hdr_rect_args(
    NeoRenderer* renderer, const NeoGuestDccInitRequest* request, const uint32_t* code,
    size_t code_dwords, const NeoGuestReadRange* child_pointer,
    const NeoGuestReadRange* child_scalars, const NeoGuestReadRange* destination_view,
    uint8_t* output, size_t output_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PREFIX_INIT
/* Describes and initializes the scalar-selected prefix in the guest worklist. */
int32_t neo_renderer_validate_guest_depth_prefix_init(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* scalar,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_depth_prefix_init(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* scalar, uint8_t* output, size_t output_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_IMAGE_OPS
#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID
/* Resolves the captured CFC1 dispatch's complete input and output views. */
int32_t neo_renderer_validate_guest_depth_pyramid(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestDepthPyramidInputs* inputs, NeoGuestDepthPyramidViews* views,
    char* error, size_t error_cap);

/* Pass freshly ordered mip 0 and tightly packed logical D32 at its guest base.
 * Provide four disjoint raw mip output spans in level order. They are updated
 * together after successful fenced native execution. */
int32_t neo_renderer_execute_guest_depth_pyramid(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestDepthPyramidInputs* inputs,
    const NeoGuestReadRange* global_mip, const NeoGuestReadRange* logical_depth,
    const NeoGuestMipWriteRange outputs[4], char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PROJECTION
/* Resolve the 6296 depth and HTILE ranges, allocation and four output mips.
 * The unused global_image and global_mip ranges are zero. */
int32_t neo_renderer_validate_guest_depth_projection(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* local_srt, NeoGuestDepthPyramidViews* views,
    char* error, size_t error_cap);

/* Supply the ordered, tightly packed 2560x1440 logical D32 surface at its
 * guest base. The disjoint raw mip spans are filled after native completion. */
int32_t neo_renderer_execute_guest_depth_projection(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* local_srt,
    const NeoGuestReadRange* logical_depth, const NeoGuestMipWriteRange outputs[4],
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DEPTH_PYRAMID_FOLLOWUP
int32_t neo_renderer_validate_guest_depth_pyramid_followup(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* local_srt, NeoGuestDepthPyramidFollowupViews* views,
    char* error, size_t error_cap);

/* Supply the ordered physical source mip and fully initialized physical output
 * spans. Only the selected mip texels are replaced. */
int32_t neo_renderer_execute_guest_depth_pyramid_followup(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request, const uint32_t* code,
    size_t code_dwords, const NeoGuestReadRange* local_srt, const NeoGuestReadRange* source_tiled,
    const NeoGuestMipWriteRange* outputs, size_t output_count, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_CULL
/* Pass the freshly ordered indirect workgroup counts, initiator 0x41, and
 * effective starts of zero. The reader fills each complete range from the same
 * ordered memory state and returns 1 for success. Only successful preparation
 * produces a handle and two exact guest output ranges. */
int32_t neo_renderer_prepare_guest_cull(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestCullPlan** out_plan,
    NeoGuestCullViews* out_views, char* error, size_t error_cap);

/* The prepared handle owns the snapshots. Supply both exact disjoint output
 * buffers. They receive the verified results together after fence completion.
 * The caller publishes both guest ranges in submission order. */
int32_t neo_renderer_execute_guest_cull(
    NeoRenderer* renderer, const NeoGuestCullPlan* plan,
    uint8_t* counts, size_t counts_size, uint8_t* list, size_t list_size,
    char* error, size_t error_cap);
void neo_renderer_free_guest_cull(NeoGuestCullPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_INDIRECT_POINT
/* Replay a positive indirect point draw using the published cull list and an
 * ordered guest reader. Supply complete initialized tightly packed D32 and
 * guest-tiled S8 planes for the 2560x1440 view. Both are updated only after
 * successful native readback. */
int32_t neo_renderer_execute_guest_indirect_point(
    NeoRenderer* renderer, const NeoGuestIndirectPointRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, uint8_t* linear_z, size_t linear_z_bytes,
    uint8_t* tiled_stencil, size_t tiled_stencil_bytes, char* error, size_t error_cap);
#ifdef NEO_RENDERER_HAS_GUEST_INDIRECT_POINT_BATCH
typedef struct NeoGuestIndirectPointDraw {
    const NeoGuestIndirectPointRequest* request;
    const uint32_t* gs;
    size_t gs_dwords;
    const uint32_t* ps;
    size_t ps_dwords;
    NeoGuestCullRead read;
    void* userdata;
} NeoGuestIndirectPointDraw;

/* Consecutive depth draws share one initialized attachment pair and commit
 * their readback together. On failure the attachments remain untouched and
 * failed_draw identifies the draw being planned or executed. */
int32_t neo_renderer_execute_guest_indirect_point_batch(
    NeoRenderer* renderer, const NeoGuestIndirectPointDraw* draws, size_t draw_count,
    uint8_t* linear_z, size_t linear_z_bytes, uint8_t* tiled_stencil, size_t tiled_stencil_bytes,
    size_t* failed_draw, char* error, size_t error_cap);
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_WORLD_MRT
typedef struct NeoGuestWorldMrtRequest {
    uint32_t struct_size;
    uint32_t reserved;
    uint32_t arguments[4];
    NeoGuestBufferRange list;
    uint32_t gs_user_data[32];
    uint32_t ps_user_data[32];
    uint32_t stencil_reference;
    uint32_t sample_masks[2];
} NeoGuestWorldMrtRequest;

typedef struct NeoGuestWorldMrtDraw {
    const NeoGuestWorldMrtRequest* request;
    const uint32_t* gs;
    size_t gs_dwords;
    const uint32_t* ps;
    size_t ps_dwords;
    NeoGuestCullRead read;
    void* userdata;
} NeoGuestWorldMrtDraw;

typedef struct NeoGuestWorldMrtPlanes {
    uint8_t* colors[5];
    size_t color_bytes;
    uint8_t* linear_z;
    size_t linear_z_bytes;
    uint8_t* tiled_stencil;
    size_t tiled_stencil_bytes;
} NeoGuestWorldMrtPlanes;

/* Replays an ordered NGG draw. For direct draws supply a zero address and
 * length in list. For indirect draws supply the retired cull arguments and list.
 * The caller verifies raster state and supplies disjoint initialized 2560x1440
 * packed color and D32 planes, plus guest-tiled S8. The synchronous reader
 * supplies immutable shader inputs up to the draw. Attachment buffers
 * change only after successful fenced readback. */
int32_t neo_renderer_execute_guest_world_mrt(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* draw,
    const NeoGuestWorldMrtPlanes* planes, char* error, size_t error_cap);

#if defined(NEO_RENDERER_HAS_GUEST_WORLD_MRT_ACE_GROUPED) || defined(NEO_RENDERER_HAS_GUEST_WORLD_MRT_INDEXED)
typedef struct NeoGuestWorldMrtPlanesAceGrouped {
    uint8_t* colors[3];
    size_t color_bytes;
    uint8_t* linear_z;
    size_t linear_z_bytes;
    uint8_t* tiled_stencil;
    size_t tiled_stencil_bytes;
} NeoGuestWorldMrtPlanesAceGrouped;
#endif

#ifdef NEO_RENDERER_HAS_GUEST_WORLD_MRT_ACE_GROUPED
/* Replays the checked three-target draw with the arena whose ACE visibility
 * publication supplied the indirect arguments and remap. Supply 1 through 4096
 * retired remap ranges from that generation. The reader must supply only checked
 * ordered inputs. GS907E with PSC94D uses the same entry point and requires a
 * single inline point and an ordered range covering its first 64 remap bytes. */
int32_t neo_renderer_execute_guest_world_mrt_ace_grouped(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* draw, NeoGuestBufferRange arena,
    const NeoGuestBufferRange* remaps, size_t remap_count,
    const NeoGuestWorldMrtPlanesAceGrouped* planes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_WORLD_MRT_INDEXED
#define NEO_GUEST_WORLD_MRT_INDEXED_READ_IMMUTABLE 0u
#define NEO_GUEST_WORLD_MRT_INDEXED_READ_RETIRED_REMAP 1u
#define NEO_GUEST_WORLD_MRT_INDEXED_READ_IMAGE 2u

typedef int32_t (*NeoGuestWorldMrtIndexedRead)(
    void* userdata, uint32_t kind, uint64_t address, uint8_t* output, size_t size);

typedef struct NeoGuestWorldMrtIndexedRequest {
    uint32_t struct_size;
    uint32_t reserved;
    uint32_t arguments[5];
    uint32_t gs_user_data[8];
    uint32_t ps_user_data[8];
    NeoGuestBufferRange remap;
} NeoGuestWorldMrtIndexedRequest;

typedef struct NeoGuestWorldMrtIndexedDraw {
    const NeoGuestWorldMrtIndexedRequest* request;
    const uint32_t* gs;
    size_t gs_dwords;
    const uint32_t* ps;
    size_t ps_dwords;
    const uint8_t* indices;
    size_t index_bytes;
    NeoGuestWorldMrtIndexedRead read;
    void* userdata;
} NeoGuestWorldMrtIndexedDraw;

/* Replays the verified three-instance GS7756/PS390E or GS2897/PSB591 draw.
 * Supply checked single-sample raster state, its original 12 or 96 index
 * bytes, and the exact retired 12-byte remap from the same generation. The
 * callback returns one on success and reads only checked ordered ranges.
 * All five initialized host attachment planes update after fenced readback. */
int32_t neo_renderer_execute_guest_world_mrt_indexed(
    NeoRenderer* renderer, const NeoGuestWorldMrtIndexedDraw* draw,
    const NeoGuestWorldMrtPlanesAceGrouped* planes, char* error, size_t error_cap);
#endif

int32_t neo_renderer_execute_guest_world_mrt_pair(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* first, const NeoGuestWorldMrtDraw* second,
    const NeoGuestWorldMrtPlanes* planes, char* error, size_t error_cap);

/* Four ordered draws reuse five private attachment planes. The caller's planes
 * change only after all four draws and fenced readback succeed. */
int32_t neo_renderer_execute_guest_world_mrt_quad(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* first, const NeoGuestWorldMrtDraw* second,
    const NeoGuestWorldMrtDraw* third, const NeoGuestWorldMrtDraw* fourth,
    const NeoGuestWorldMrtPlanes* planes, char* error, size_t error_cap);

/* Two or four ordered draws. On success the 7,200-byte bitmap records changes
 * after each intermediate draw relative to the supplied initial depth. Bits
 * are indexed by top-down row-major 8x8 tile, low bit first in each byte. */
int32_t neo_renderer_execute_guest_world_mrt_with_depth_history(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* const* draws, size_t draw_count,
    const NeoGuestWorldMrtPlanes* planes, uint8_t* depth_history, size_t depth_history_bytes,
    char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_WORLD_MRT_EXTENDED
typedef struct NeoGuestWorldMrtPlanesExtended {
    uint8_t* colors[6];
    size_t color_bytes;
    uint8_t* linear_z;
    size_t linear_z_bytes;
    uint8_t* tiled_stencil;
    size_t tiled_stencil_bytes;
} NeoGuestWorldMrtPlanesExtended;

/* The same ordered replay contract for a shader with six color outputs. */
int32_t neo_renderer_execute_guest_world_mrt_extended(
    NeoRenderer* renderer, const NeoGuestWorldMrtDraw* draw,
    const NeoGuestWorldMrtPlanesExtended* planes, char* error, size_t error_cap);
#endif
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT
/* Executes a verified direct skinned point draw from a synchronous ordered guest
 * reader. The caller verifies the raster and depth/stencil state, including
 * stencil reference 64. Supply disjoint, initialized 2560x1440 tightly packed
 * D32 and guest-tiled S8 planes. Both change only after verified native readback. */
int32_t neo_renderer_execute_guest_direct_skin_point(
    NeoRenderer* renderer, const NeoGuestDirectSkinPointRequest* request,
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    NeoGuestCullRead read, void* userdata, uint8_t* linear_z, size_t linear_z_bytes,
    uint8_t* tiled_stencil, size_t tiled_stencil_bytes, char* error, size_t error_cap);

#ifdef NEO_RENDERER_HAS_GUEST_DIRECT_SKIN_POINT_BATCH
typedef struct NeoGuestDirectSkinPointDraw {
    const NeoGuestDirectSkinPointRequest* request;
    const uint32_t* gs;
    size_t gs_dwords;
    const uint32_t* ps;
    size_t ps_dwords;
    NeoGuestCullRead read;
    void* userdata;
} NeoGuestDirectSkinPointDraw;

/* Executes up to 64 consecutive draws on the same planes. The read callbacks
 * sample the same ordered memory state. Publishes both planes only on success
 * and reports the zero-based draw index on a per-draw failure. */
int32_t neo_renderer_execute_guest_direct_skin_point_batch(
    NeoRenderer* renderer, const NeoGuestDirectSkinPointDraw* draws, size_t draw_count,
    uint8_t* linear_z, size_t linear_z_bytes, uint8_t* tiled_stencil, size_t tiled_stencil_bytes,
    size_t* failed_draw, char* error, size_t error_cap);
#endif
#endif

/* Validates the full 64 KiB guest mip-tail tile. On success, storage holds the
 * updated tile with its other mips and padding preserved. */
int32_t neo_renderer_validate_guest_image_clear(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestBufferRange* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_image_clear(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, uint8_t* storage, size_t storage_bytes,
    char* error, size_t error_cap);

/* The SRT holds the checked guest destination and source descriptors. Supply
 * the complete immutable source mip tagged with source.mip.address. DCC views
 * use resolved tight RGBA8. Metadata-free linear format 60 views use the exact
 * raw four bytes per texel, with allocation equal to mip. Output is a separate
 * buffer of destination.mip.bytes, written only on success. */
int32_t neo_renderer_validate_guest_image_copy(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, NeoGuestImageCopyRanges* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_image_copy(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* source_pixels, uint8_t* output_pixels, size_t output_bytes,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_ATLAS_COPY
/* Resolve the complete native source and destination storage ranges. Execute
 * requires the current full guest-tiled destination snapshot and the immutable
 * guest-tiled source tagged with source.address. Keep them disjoint from each
 * other and the other inputs. On success, only the validated tile changes. */
int32_t neo_renderer_validate_guest_atlas_copy(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestAtlasCopyViews* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_atlas_copy(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, const NeoGuestReadRange* source_tiled,
    uint8_t* destination_tiled, size_t destination_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_WORKLIST
/* Validate a captured direct work-list dispatch. Pass null constants for the
 * initialization shader. Execute takes the current ordered buffer snapshots
 * in SRT descriptor order. All storage must be disjoint and stays unchanged
 * on failure. The work-list build exposes only 12 argument bytes. */
int32_t neo_renderer_validate_guest_worklist(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestWorklistViews* output, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_worklist(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, const NeoGuestWorklistBuffer* storage,
    size_t storage_count, char* error, size_t error_cap);

/* Validate the exact indirect consumer with zeroed request.groups. Pass a null
 * ordered_args for structural preflight only. At consumption pass the newly
 * produced and tagged twelve-byte snapshot. Only [0, 1, 1] is admitted. */
int32_t neo_renderer_check_guest_worklist_indirect(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    uint64_t args_address, const NeoGuestReadRange* ordered_args,
    NeoGuestWorklistViews* output, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_TILE_LIST
typedef struct NeoGuestTileListPlan NeoGuestTileListPlan;
typedef struct NeoGuestTileListProof {
    NeoGuestBufferRange metadata;
    NeoGuestBufferRange arguments[2];
} NeoGuestTileListProof;

/* The proof identifies actual completed writes. The checked reader supplies
 * immutable guest bytes and the native dispatch verifies all buffers unchanged. */
int32_t neo_renderer_prepare_guest_tile_list(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestTileListProof* proof, NeoGuestCullRead read, void* userdata,
    NeoGuestTileListPlan** plan, NeoGuestBufferRange* color, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_tile_list(
    NeoRenderer* renderer, const NeoGuestTileListPlan* plan, char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list(NeoGuestTileListPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_TILE_LIST_CLEAR
typedef struct NeoGuestTileListClearPlan NeoGuestTileListClearPlan;
/* The reader supplies the original SRT and the row pitch from the completed DMA.
 * The output array has two ranges in original SRT order. */
int32_t neo_renderer_prepare_guest_tile_list_clear(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestTileListClearPlan** plan,
    NeoGuestBufferRange output_ranges[2], char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_tile_list_clear(
    NeoRenderer* renderer, const NeoGuestTileListClearPlan* plan,
    uint8_t* counts, size_t counts_bytes, uint8_t* indices, size_t indices_bytes,
    char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list_clear(NeoGuestTileListClearPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_TILE_LIST_COLOR
typedef struct NeoGuestTileListColorPlan NeoGuestTileListColorPlan;
int32_t neo_renderer_prepare_guest_tile_list_color(
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    uint64_t local, uint32_t scissor_band, NeoGuestCullRead read, void* userdata,
    NeoGuestTileListColorPlan** plan, char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_tile_list_color(
    NeoRenderer* renderer, const NeoGuestTileListColorPlan* plan,
    uint8_t* color, size_t color_bytes, const uint8_t* linear_z, size_t linear_z_bytes,
    const uint8_t* tiled_stencil, size_t tiled_stencil_bytes, char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list_color(NeoGuestTileListColorPlan* plan);

typedef struct NeoGuestTileListStencilPlan NeoGuestTileListStencilPlan;
int32_t neo_renderer_prepare_guest_tile_list_stencil(
    const uint32_t* gs, size_t gs_dwords, const uint32_t* ps, size_t ps_dwords,
    uint64_t descriptors, uint64_t attributes, uint64_t pixel, uint32_t scissor_band,
    NeoGuestCullRead read, void* userdata, NeoGuestTileListStencilPlan** plan,
    char* error, size_t error_cap);
/* The completed draw updates guest-tiled S8 while preserving its padding. */
int32_t neo_renderer_execute_guest_tile_list_stencil(
    NeoRenderer* renderer, const NeoGuestTileListStencilPlan* plan,
    const uint8_t* linear_z, size_t linear_z_bytes, uint8_t* tiled_stencil,
    size_t tiled_stencil_bytes, char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list_stencil(NeoGuestTileListStencilPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_TILE_LIST_SETUP
typedef struct NeoGuestTileListSetupPlan NeoGuestTileListSetupPlan;
/* The ordered reader supplies the original SRT. The five ranges are returned
 * in SRT order. */
int32_t neo_renderer_prepare_guest_tile_list_setup(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestTileListSetupPlan** plan,
    NeoGuestBufferRange output_ranges[5], char* error, size_t error_cap);
/* Supply five exact storage ranges in SRT order. The first two contain their
 * ordered argument-record preimages. All five are updated only on success. */
int32_t neo_renderer_execute_guest_tile_list_setup(
    NeoRenderer* renderer, const NeoGuestTileListSetupPlan* plan,
    const NeoGuestWorklistBuffer* storage, size_t storage_count, char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list_setup(NeoGuestTileListSetupPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_TILE_LIST_RASTER_SETUP
typedef struct NeoGuestTileListRasterSetupPlan NeoGuestTileListRasterSetupPlan;
/* The reader supplies the ordered SRT and viewport fields. Output ranges
 * are the argument records, count rows and physical tile image in that order. */
int32_t neo_renderer_prepare_guest_tile_list_raster_setup(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    NeoGuestCullRead read, void* userdata, NeoGuestTileListRasterSetupPlan** plan,
    NeoGuestBufferRange output_ranges[3], char* error, size_t error_cap);
/* Supply the ordered preimage of each complete range, with storage_count == 3.
 * All three buffers are updated only on success, preserving untouched bytes. */
int32_t neo_renderer_execute_guest_tile_list_raster_setup(
    NeoRenderer* renderer, const NeoGuestTileListRasterSetupPlan* plan,
    const NeoGuestWorklistBuffer* storage, size_t storage_count, char* error, size_t error_cap);
void neo_renderer_destroy_guest_tile_list_raster_setup(NeoGuestTileListRasterSetupPlan* plan);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_DOWNSAMPLE
/* Validate the exact SRT, constants and physical mip views. Supported programs
 * return two, three or four mips in ascending order. Mips may share their
 * physical guest tail range. */
int32_t neo_renderer_validate_guest_downsample(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestDownsampleViews* output, char* error, size_t error_cap);

/* The source is resolved tight RGBA8 at the validated source address. Provide
 * the validated number of host output buffers in ascending mip order, each
 * tagged with its mip level and guest data address. Each buffer holds side² *
 * 4 bytes of tight RGBA8. Host buffers must be disjoint. All outputs are
 * published only after the native result for every mip has been verified. */
int32_t neo_renderer_execute_guest_downsample(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, const NeoGuestReadRange* source_rgba8,
    const NeoGuestMipWriteRange* outputs, size_t output_count,
    char* error, size_t error_cap);

/* Writes one mip of the measured 2048×2048, 12-level PS5 R_X_64KB RGBA8 chain.
 * tiled starts at the validated mip data address (or the shared tail block).
 * All bytes outside this mip's texels retain their previous values. */
int32_t neo_renderer_tile_guest_color_mip(
    uint32_t level, const uint8_t* rgba, size_t rgba_bytes,
    uint8_t* tiled, size_t tiled_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_FP16_MIPS
int32_t neo_renderer_validate_guest_fp16_mips(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestDownsampleViews* output, char* error, size_t error_cap);
/* Supply the complete initialized raw mip chain in guest layout. */
int32_t neo_renderer_execute_guest_fp16_mips(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, uint8_t* guest_storage,
    size_t storage_bytes, char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLOCK_ENCODE
/* Constants points to two address-tagged four-byte ranges at the scalar
 * pointer and at that pointer plus eight. The pointer is at SRT+0x60 for
 * BC1 and SRT+0x40 for BC3/BC7. Mip ranges include physical padding. */
int32_t neo_renderer_validate_guest_block_encode(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* constants,
    NeoGuestBlockEncodeViews* output, char* error, size_t error_cap);

/* The source is tight RGBA8 storage from the ordered producer, tagged
 * with source_mip.address. Guest storage covers the validated full output
 * allocation. BC1 samples UNORM and BC3/BC7 sample sRGB. The checked mip's
 * blocks are replaced after fence completion. */
int32_t neo_renderer_execute_guest_block_encode(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* constants, const NeoGuestReadRange* source_rgba8,
    uint8_t* guest_storage, size_t guest_storage_size,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_STENCIL_FILTER
/* Validation takes the 72-byte SRT and the two address-tagged 4-byte scalar
 * reads for the extent and stencil bit. It returns the exact 2048x2048 guest
 * DX-tiled S8 plane and the RGBA8 mip-zero color/metadata ranges.
 *
 * Supply the complete immutable S8 plane at output.stencil.address and the
 * latest resolved color mip as tight RGBA8, with output.color.mip.bytes. Keep
 * all inputs stable and the RGBA8 and error buffers disjoint from each other
 * and the inputs. The RGBA8 buffer is updated only on success. */
int32_t neo_renderer_validate_guest_stencil_filter(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, const NeoGuestReadRange* width,
    const NeoGuestReadRange* bit, NeoGuestStencilFilterRanges* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_stencil_filter(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* width, const NeoGuestReadRange* bit,
    const NeoGuestReadRange* stencil_tiled, uint8_t* rgba8, size_t rgba8_size,
    char* error, size_t error_cap);
#endif

#ifdef NEO_RENDERER_HAS_GUEST_BLOCK_COPY
/* Validates the 64-byte SRT and reports the exact raw tiled mip ranges. The
 * side counts raw elements. Checked format 62 uses eight bytes per element;
 * format 75 uses sixteen. A shared tail range holds other mips.
 *
 * Supply the current immutable source snapshot tagged with source.mip.address
 * and the current destination snapshot of destination.mip.bytes. Keep all
 * inputs stable and the destination and error buffers disjoint from each
 * other and the inputs. The destination changes only on success, and any
 * other levels and padding within it retain their previous bytes. */
int32_t neo_renderer_validate_guest_block_copy(
    const NeoGuestImageOpRequest* request, const uint32_t* code, size_t code_dwords,
    const NeoGuestReadRange* srt, NeoGuestBlockCopyViews* output,
    char* error, size_t error_cap);
int32_t neo_renderer_execute_guest_block_copy(
    NeoRenderer* renderer, const NeoGuestImageOpRequest* request,
    const uint32_t* code, size_t code_dwords, const NeoGuestReadRange* srt,
    const NeoGuestReadRange* source_tiled, uint8_t* destination_tiled,
    size_t destination_bytes, char* error, size_t error_cap);
#endif

/* Writes tightly packed RGBA8 into one PS5 R_X_64KB render target, using the
 * original bytes in tiled as padding. The two buffers must be disjoint. */
int32_t neo_renderer_tile_guest_rgba8(uint32_t width, uint32_t height,
                                      uint32_t pipe_bank_xor,
                                      const uint8_t* rgba8, size_t rgba8_size,
                                      uint8_t* tiled, size_t tiled_size,
                                      char* error, size_t error_cap);

/* Reads a fully expanded PS5 R_X_64KB render target as tightly packed RGBA8.
 * The two buffers must be disjoint. */
int32_t neo_renderer_detile_guest_rgba8(uint32_t width, uint32_t height,
                                        uint32_t pipe_bank_xor,
                                        const uint8_t* tiled, size_t tiled_size,
                                        uint8_t* rgba8, size_t rgba8_size,
                                        char* error, size_t error_cap);

/* Direct drive: the guest's own draws and dispatches, run from guest memory mapped at guest
 * GPU addresses. A handle is used from one thread at a time. Calls return 0 on success. */
#define NEO_RENDERER_HAS_DIRECT 1
typedef struct NeoDirect NeoDirect;
typedef struct NeoDirectReg {
    uint32_t offset;
    uint32_t value;
} NeoDirectReg;
typedef struct NeoDirectProgram {
    uint32_t pgm_lo;
    uint32_t wave32;
    uint64_t guest_va;
    uint64_t hash;
    const uint32_t* code;
    size_t code_dwords;
} NeoDirectProgram;
typedef struct NeoDirectDraw {
    const NeoDirectReg* context;
    size_t context_count;
    const NeoDirectReg* shader;
    size_t shader_count;
    const NeoDirectReg* uconfig;
    size_t uconfig_count;
    const NeoDirectProgram* programs;
    size_t program_count;
    uint32_t primitive_type;
    uint32_t index_type;
    uint32_t instances;
    uint32_t initiator;
    uint32_t launch; /* 0 auto, 1 indexed, 2 indirect, 3 indexed indirect */
    uint32_t vertices;
    uint64_t index_va;
    uint32_t max_indices;
    uint32_t indirect_body[4];
    uint64_t indirect_base;
} NeoDirectDraw;
typedef struct NeoDirectDispatch {
    NeoDirectProgram program;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t threads[3];
    uint32_t start[3];
    const NeoDirectReg* user;
    size_t user_count;
    uint32_t launch; /* 0 direct, 1 indirect */
    uint32_t counts[3];
    uint32_t initiator;
    uint64_t args_va;
} NeoDirectDispatch;
typedef struct NeoDirectRange {
    uint64_t address;
    uint64_t bytes;
} NeoDirectRange;
typedef struct NeoDirectStats {
    uint64_t draws;
    uint64_t dispatches;
    uint64_t submits;
    uint64_t lowered;
    uint64_t guest_bytes;
    uint64_t guest_buffers;
    uint64_t gpu_ns;
    uint64_t backing_bytes;
    uint64_t backing_buffers;
} NeoDirectStats;
NeoDirect* neo_direct_open(const char* node, char* error, size_t error_cap);
/* Has hold and release called around every submission, from the thread that drives the
 * handle. hold returns true once guest mappings can no longer change, until release; it must
 * not wait. */
void neo_direct_set_memory_guard(NeoDirect* direct, bool (*hold)(void), void (*release)(void));
void neo_direct_close(NeoDirect* direct);
int32_t neo_direct_sync_memory(NeoDirect* direct, const NeoDirectRange* ranges, size_t count,
                               char* error, size_t error_cap);
int32_t neo_direct_draw(NeoDirect* direct, const NeoDirectDraw* draw, char* error, size_t error_cap);
int32_t neo_direct_dispatch(NeoDirect* direct, const NeoDirectDispatch* dispatch, char* error,
                            size_t error_cap);
void neo_direct_barrier(NeoDirect* direct);
int32_t neo_direct_flush(NeoDirect* direct, char* error, size_t error_cap);
/* bank: 0 context, 1 SH, 2 uconfig. */
int32_t neo_direct_set(NeoDirect* direct, uint32_t bank, uint32_t offset, const uint32_t* values, size_t count,
                       char* error, size_t error_cap);
/* kind: 0 plain, 1 launches GPU work, 2 state replayed under key at each new submission, 3 an event
   that makes the pipeline write memory. */
int32_t neo_direct_packet(NeoDirect* direct, const uint32_t* words, size_t count, uint32_t kind, uint32_t key,
                          char* error, size_t error_cap);
int32_t neo_direct_bind(NeoDirect* direct, const NeoDirectProgram* program, uint32_t rsrc1, char* error,
                        size_t error_cap);
void neo_direct_reset_state(NeoDirect* direct);
/* Context registers return to the cleared state, then take values[i] at offsets[i]. */
int32_t neo_direct_reset_context(NeoDirect* direct, const uint32_t* offsets, const uint32_t* values, size_t count,
                                 char* error, size_t error_cap);
int32_t neo_direct_write(NeoDirect* direct, uint64_t va, const uint32_t* words, size_t count, char* error,
                         size_t error_cap);
int32_t neo_direct_copy(NeoDirect* direct, uint64_t source, uint64_t target, uint64_t bytes, char* error,
                        size_t error_cap);
/* meta_va is the surface's color-compression metadata, or 0; meta_bits are then the T# word 6
 * fields below the metadata address (block sizes, pipe alignment, enable). */
int32_t neo_direct_read_surface(NeoDirect* direct, uint64_t base_va, uint32_t width, uint32_t height,
                                uint32_t sw_mode, uint64_t meta_va, uint32_t meta_bits, uint32_t* out,
                                char* error, size_t error_cap);
void neo_direct_stats(const NeoDirect* direct, NeoDirectStats* stats);
/* Gives the GPU the memory file behind the guest's shared memory (sealed against shrinking, size
 * in whole pages). Views of the file inside the guest window are then mapped from buffers of the
 * file itself, with no pinning of host mappings at each submission. */
/* epoch returns a count that moves whenever the host's mappings change (after the change is in
 * place). The host's mappings are then read again only when it has moved. */
void neo_direct_set_memory_epoch(NeoDirect* direct, uint64_t (*epoch)(void));
int32_t neo_direct_set_backing(NeoDirect* direct, int memfd, uint64_t size, char* error, size_t error_cap);

#ifdef __cplusplus
}
#endif

#endif
