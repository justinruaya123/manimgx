// Windows-only CUDA/NVENC bridge. No SDK installation or CUDA DLL import at startup.
// Each call can run on a different Python thread. Balance its CUDA context stack.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <new>
#include <cstdio>
#include <cstring>
#include "dynlink_cuda.h"
#include "nvEncodeAPI.h"

namespace {
#define CUDA_CALLS(X) \
    X(cuInit) X(cuDeviceGetCount) X(cuDeviceGet) X(cuDeviceGetUuid) \
    X(cuDevicePrimaryCtxRetain) X(cuDevicePrimaryCtxRelease) \
    X(cuCtxPushCurrent_v2) X(cuCtxPopCurrent_v2) \
    X(cuImportExternalMemory) X(cuExternalMemoryGetMappedBuffer) \
    X(cuMemFree_v2) X(cuDestroyExternalMemory)
#define CHECK(call) do { int rc = (call); if (rc) { \
    snprintf(error, 256, "%.175s returned %d", #call, rc); return false; } } while (0)

struct Session {
    HMODULE cuda = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    HMODULE nv = LoadLibraryExW(L"nvEncodeAPI64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#define FIELD(name) t##name *name = nullptr;
    CUDA_CALLS(FIELD)
#undef FIELD
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUexternalMemory external = nullptr;
    CUdeviceptr pixels = 0;
    NV_ENCODE_API_FUNCTION_LIST api{};
    void *encoder = nullptr;
    NV_ENC_REGISTERED_PTR input = nullptr;
    NV_ENC_OUTPUT_PTR output = nullptr;
    NV_ENC_INPUT_PTR mapped = nullptr;
    bool locked = false;
    unsigned width, height, pitch;

    struct Current {
        Session &s;
        bool ok;
        explicit Current(Session &session) : s(session), ok(!s.cuCtxPushCurrent_v2(s.context)) {}
        ~Current() { CUcontext old; if (ok) s.cuCtxPopCurrent_v2(&old); }
    };

    ~Session() {
        if (context) {
            {
                Current guard(*this);
                if (locked) api.nvEncUnlockBitstream(encoder, output);
                if (mapped) api.nvEncUnmapInputResource(encoder, mapped);
                if (input) api.nvEncUnregisterResource(encoder, input);
                if (output) api.nvEncDestroyBitstreamBuffer(encoder, output);
                if (encoder) api.nvEncDestroyEncoder(encoder);
                if (pixels) cuMemFree_v2(pixels);
                if (external) cuDestroyExternalMemory(external);
            }
            cuDevicePrimaryCtxRelease(device);
        }
        if (nv) FreeLibrary(nv);
        if (cuda) FreeLibrary(cuda);
    }

    bool open(const void *uuid, HANDLE handle, uint64_t size, unsigned fps, char *error) {
        CHECK(!cuda || !nv);
#define LOAD(name) name = reinterpret_cast<t##name *>(GetProcAddress(cuda, #name)); CHECK(!name);
        CUDA_CALLS(LOAD)
#undef LOAD
        CHECK(cuInit(0));
        int count = 0;
        CHECK(cuDeviceGetCount(&count));
        bool matched = false;
        for (int i = 0; i < count; ++i) {
            CUuuid id{};
            CHECK(cuDeviceGet(&device, i));
            CHECK(cuDeviceGetUuid(&id, device));
            if (!memcmp(id.bytes, uuid, sizeof(id.bytes))) { matched = true; break; }
        }
        CHECK(!matched);
        CHECK(cuDevicePrimaryCtxRetain(&context, device));
        Current guard(*this);
        CHECK(!guard.ok);
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC memory{};
        memory.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
        memory.handle.win32.handle = handle;
        memory.size = size;
        CHECK(cuImportExternalMemory(&external, &memory));
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer{};
        buffer.size = uint64_t(pitch) * height * 3 / 2;
        CHECK(cuExternalMemoryGetMappedBuffer(&pixels, external, &buffer));

        auto create = reinterpret_cast<decltype(&NvEncodeAPICreateInstance)>(
            GetProcAddress(nv, "NvEncodeAPICreateInstance"));
        CHECK(!create);
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        CHECK(create(&api));
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS session{};
        session.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        session.apiVersion = NVENCAPI_VERSION;
        session.device = context;
        session.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        CHECK(api.nvEncOpenEncodeSessionEx(&session, &encoder));
        NV_ENC_INITIALIZE_PARAMS init{};
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = NV_ENC_CODEC_H264_GUID;
        init.presetGUID = NV_ENC_PRESET_P1_GUID;
        init.tuningInfo = NV_ENC_TUNING_INFO_LOSSLESS;
        init.encodeWidth = init.darWidth = width;
        init.encodeHeight = init.darHeight = height;
        init.frameRateNum = fps;
        init.frameRateDen = 1;
        init.enablePTD = 1;
        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        CHECK(api.nvEncGetEncodePresetConfigEx(encoder, init.encodeGUID, init.presetGUID, init.tuningInfo, &preset));
        auto &cfg = preset.presetCfg;
        cfg.frameIntervalP = 1;
        // Bound the decode window for reverse playback. Sections also force an IDR.
        cfg.gopLength = cfg.encodeCodecConfig.h264Config.idrPeriod = 12;
        cfg.rcParams.enableLookahead = 0;
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        cfg.rcParams.constQP = {};
        init.encodeConfig = &cfg;
        CHECK(api.nvEncInitializeEncoder(encoder, &init));
        NV_ENC_CREATE_BITSTREAM_BUFFER bits{};
        bits.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        CHECK(api.nvEncCreateBitstreamBuffer(encoder, &bits));
        output = bits.bitstreamBuffer;
        NV_ENC_REGISTER_RESOURCE resource{};
        resource.version = NV_ENC_REGISTER_RESOURCE_VER;
        resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        resource.width = width;
        resource.height = height;
        resource.pitch = pitch;
        resource.resourceToRegister = reinterpret_cast<void *>(pixels);
        resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        CHECK(api.nvEncRegisterResource(encoder, &resource));
        input = resource.registeredResource;
        return true;
    }
};
}

extern "C" void *gx_open(const void *uuid, HANDLE handle, uint64_t size, unsigned w,
                         unsigned h, unsigned pitch, unsigned fps, char *error) {
    auto s = new(std::nothrow) Session();
    if (!s) return nullptr;
    s->width = w;
    s->height = h;
    s->pitch = pitch;
    if (!s->open(uuid, handle, size, fps, error)) { delete s; return nullptr; }
    return s;
}

extern "C" bool gx_encode(Session *s, bool key, const void **data, unsigned *size, char *error) {
    Session::Current guard(*s);
    CHECK(!guard.ok);
    if (s->locked) {
        CHECK(s->api.nvEncUnlockBitstream(s->encoder, s->output));
        s->locked = false;
    }
    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = s->input;
    CHECK(s->api.nvEncMapInputResource(s->encoder, &map));
    s->mapped = map.mappedResource;
    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.inputWidth = s->width;
    picture.inputHeight = s->height;
    picture.inputPitch = s->pitch;
    picture.inputBuffer = s->mapped;
    picture.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    picture.outputBitstream = s->output;
    // Each section starts an independently playable group.
    if (key) picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    CHECK(s->api.nvEncEncodePicture(s->encoder, &picture));
    NV_ENC_LOCK_BITSTREAM lock{};
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = s->output;
    CHECK(s->api.nvEncLockBitstream(s->encoder, &lock));
    s->locked = true;
    CHECK(s->api.nvEncUnmapInputResource(s->encoder, s->mapped));
    s->mapped = nullptr;
    *data = lock.bitstreamBufferPtr;
    *size = lock.bitstreamSizeInBytes;
    return true;
}

extern "C" void gx_close(Session *s) { delete s; }
