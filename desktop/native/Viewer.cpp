// Qt owns the child HWND and sends all calls on the GUI thread.
// Adapted from the lab fullscreen triangle and linear sampler.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_3.h>
#include <memory>
#include <unordered_map>
#include <windows.h>
#include <wrl/client.h>

#define MC_API extern "C" __declspec(dllexport)
#define TRY(expr)                                                                                                      \
    do                                                                                                                 \
    {                                                                                                                  \
        const HRESULT result_ = (expr);                                                                                \
        if (FAILED(result_))                                                                                           \
            return result_;                                                                                            \
    } while (0)

namespace
{
using Microsoft::WRL::ComPtr;
constexpr auto colorFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
bool validSize(int w, int h)
{
    constexpr int limit = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    return w > 0 && h > 0 && w <= limit && h <= limit;
}
constexpr char triangle[] = R"(
float4 vertex(uint index : SV_VertexID) : SV_Position {
    return float4(index == 1 ? 3 : -1, index == 2 ? -3 : 1, 0, 1);
}
)";
struct Canvas
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11VertexShader> vertex;
    ComPtr<ID3D11Buffer> constants;
    ComPtr<ID3D11SamplerState> sampler;
    ComPtr<ID3D11RasterizerState> scissors;

    HRESULT initialize(D3D_DRIVER_TYPE driver)
    {
        TRY(D3D11CreateDevice(nullptr, driver, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION,
                              &device, nullptr, &context));
        ComPtr<ID3DBlob> vs;
        TRY(D3DCompile(triangle, sizeof(triangle) - 1, "Triangle", nullptr, nullptr, "vertex", "vs_4_0",
                       D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vs, nullptr));
        TRY(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex));
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        TRY(device->CreateSamplerState(&sd, &sampler));
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = rd.ScissorEnable = TRUE;
        TRY(device->CreateRasterizerState(&rd, &scissors));
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 16 * sizeof(float);
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        return device->CreateBuffer(&bd, nullptr, &constants);
    }
};
constexpr char layerShader[] = R"(
cbuffer View : register(b0) {
 float4 dest; // top left and size, physical pixels
 float4 bounds; // half-open clipping box
 float4 fx; // effect, gain, rotation, projection
 float4 weights; // four diagonal H-alpha bands used in the reference mockup
};
Texture2D photo : register(t0);
Texture2D marks : register(t1);
SamplerState linearClamp : register(s0);
float3 encodeRGB(float3 x) {
 x = saturate(x);
 return lerp(12.92*x, 1.055*pow(x,1.0/2.4)-.055,step(.0031308,x));
}
float3 decodeRGB(float3 x) {
 return lerp(x/12.92,pow((x+.055)/1.055,2.4),step(.04045,x));
}
float4 layer(float4 pos: SV_Position) : SV_Target {
 float2 q=pos.xy;
 if(any(q<bounds.xy)||any(q>=bounds.zw)) discard;
 float2 p=q-dest.xy-.5*dest.zw;
 float s=sin(fx.z), c=cos(fx.z);
 float2 t=float2(c*p.x+s*p.y,-s*p.x+c*p.y);
 float2 uv=t/dest.zw+.5;
 if (fx.w==7) {
   float2 polar=t*2/min(dest.z,dest.w);
   if(length(polar)>1) discard;
   uv=float2(1-abs(atan2(polar.x,polar.y))/3.14159265,pow(length(polar),.86));
 } else if (fx.w>0) {
   float2 q0=uv*2-1;
   if(fx.w==1)q0=float2(atan(1.38*q0.x)/.944,q0.y/sqrt(1+.95*q0.x*q0.x));
   if(fx.w==3)q0.y=sin(q0.y*1.04)/.863;
   if(fx.w==4)q0*=float2(1.5,1.17)/(1+.56*dot(q0*q0,float2(1,.31)));
   if(fx.w==5)q0.y=sinh(q0.y*1.12)/1.37;
   if(fx.w==6)q0.x=sinh(q0.x*1.12)/1.37;
   uv=q0*.5+.5;
   uv.x=frac(uv.x);
   uv.y=saturate(uv.y);
 }
 if(any(uv<0)||any(uv>1)) discard;
 float4 sampleColor=photo.SampleGrad(linearClamp,uv,float2(c,-s)/dest.zw,float2(s,c)/dest.zw);
 float3 rgb=sampleColor.rgb;
 if (fx.x>=2 && fx.x<=4) {
    float3 v=encodeRGB(rgb);
    float signal=max(0,v.r-v.g-.02745)*2.6+max(0,v.b-v.g)*.095;
    float factor=dot(uv,float2(.75945,.24055));
    float band=lerp(weights.x,weights.y,saturate((factor-.31)/.08));
    band=lerp(band,weights.z,saturate((factor-.48)/.06));
    band=lerp(band,weights.w,saturate((factor-.63)/.08));
    float3 red=saturate(float3(1.22,.11,.27)*signal);
    v.r=max(0,v.r-signal*.26);
    if(fx.x==4)v=float3(.051,.055,.063);
    rgb=decodeRGB(fx.x==2 ? saturate(dot(red,float3(.2126,.7152,.0722))*fx.y).xxx :
      1-(1-v)*(1-red*saturate(fx.y*band)*sampleColor.a));
 }
 return float4(rgb,sampleColor.a);
}
float4 finish(float4 pos: SV_Position) : SV_Target {
 int3 p=int3(pos.xy,0);
 float4 ink=marks.Load(p);
 // Composite only once after tiles replace the overview, in linear light.
 float4 pixel=photo.Load(p);
 uint2 cell=uint2(pos.xy/dest.x);
 float3 bg=((cell.x+cell.y)&1) ? float3(37,39,42) : float3(48,50,54);
 float3 rgb=pixel.rgb+(1-saturate(pixel.a))*decodeRGB(bg/255.);
 return float4(encodeRGB(rgb)*(1-ink.a)+ink.rgb,1);
}
)";
constexpr char panoramaShader[] =
#include "PanoramaShader.inc"
    ;

struct PanoramaParams
{
    float dest[4], bounds[4];
    float target[4], source[4];
    float targetAxes[4], rotation[3][4], sourceAxes[4], options[4];
};
static_assert(sizeof(PanoramaParams) == 160);

struct Surface
{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11RenderTargetView> rtv;
    HRESULT create(Canvas &c, int w, int h, DXGI_FORMAT fmt, bool target, bool mip = false)
    {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = w;
        td.Height = h;
        td.ArraySize = td.SampleDesc.Count = 1;
        td.MipLevels = mip ? 0 : 1;
        td.Format = fmt;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (target || mip)
            td.BindFlags |= D3D11_BIND_RENDER_TARGET;
        if (mip)
            td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
        TRY(c.device->CreateTexture2D(&td, nullptr, &tex));
        TRY(c.device->CreateShaderResourceView(tex.Get(), nullptr, &srv));
        if (target)
            TRY(c.device->CreateRenderTargetView(tex.Get(), nullptr, &rtv));
        return S_OK;
    }
};
constexpr auto bgra = DXGI_FORMAT_B8G8R8A8_UNORM;
struct Viewer
{
    Canvas core;
    ComPtr<IDXGISwapChain1> chain;
    ComPtr<ID3D11Texture2D> back;
    ComPtr<ID3D11PixelShader> layer, finish, panorama;
    ComPtr<ID3D11Buffer> panoramaConstants;
    ComPtr<ID3D11SamplerState> panoramaClamp, panoramaWrap;
    HRESULT panoramaStatus = E_FAIL;
    Surface hdr, overlay, output;
    Surface framed;
    int framedWidth = 0, framedHeight = 0;
    std::unordered_map<int, Surface> tiles;
    int width = 0, height = 0;
    HRESULT init(HWND hwnd, bool warp)
    {
        TRY(core.initialize(warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE));
        for (auto name : {"layer", "finish"})
        {
            ComPtr<ID3DBlob> code, error;
            HRESULT hr = D3DCompile(layerShader, sizeof(layerShader) - 1, "QtView", nullptr, nullptr, name, "ps_4_0",
                                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &error);
            if (FAILED(hr))
            {
                if (error)
                    std::fprintf(stderr, "%s", static_cast<char *>(error->GetBufferPointer()));
                return hr;
            }
            auto &shaderOut = name[0] == 'l' ? layer : finish;
            TRY(core.device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &shaderOut));
        }
        // An unavailable panorama shader can fall back without disabling other views.
        panoramaStatus = initializePanorama();
        if (hwnd)
        {
            ComPtr<IDXGIDevice> dx;
            ComPtr<IDXGIAdapter> adapter;
            ComPtr<IDXGIFactory2> factory;
            TRY(core.device.As(&dx));
            TRY(dx->GetAdapter(&adapter));
            TRY(adapter->GetParent(IID_PPV_ARGS(&factory)));
            DXGI_SWAP_CHAIN_DESC1 sd{};
            sd.Width = sd.Height = 2;
            sd.SampleDesc.Count = 1;
            sd.Format = bgra;
            sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            sd.BufferCount = 2;
            sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
            TRY(factory->CreateSwapChainForHwnd(core.device.Get(), hwnd, &sd, nullptr, nullptr, &chain));
            factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        }
        return S_OK;
    }
    HRESULT initializePanorama()
    {
        ComPtr<ID3DBlob> code, error;
        HRESULT hr = D3DCompile(panoramaShader, sizeof(panoramaShader) - 1, "Panorama", nullptr, nullptr,
                                "panorama", "ps_4_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &error);
        if (FAILED(hr))
        {
            if (error)
                std::fprintf(stderr, "%s", static_cast<char *>(error->GetBufferPointer()));
            return hr;
        }
        TRY(core.device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &panorama));
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = sizeof(PanoramaParams);
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        TRY(core.device->CreateBuffer(&bd, nullptr, &panoramaConstants));
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_BORDER;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        TRY(core.device->CreateSamplerState(&sd, &panoramaClamp));
        sd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
        return core.device->CreateSamplerState(&sd, &panoramaWrap);
    }
    HRESULT resize(int w, int h)
    {
        if (width == w && height == h)
            return S_OK;
        width = height = 0;
        core.context->ClearState();
        back.Reset();
        hdr = {};
        overlay = {};
        output = {};
        if (chain)
        {
            TRY(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0));
            TRY(chain->GetBuffer(0, IID_PPV_ARGS(&back)));
        }
        TRY(hdr.create(core, w, h, colorFormat, true));
        TRY(output.create(core, w, h, bgra, true));
        TRY(overlay.create(core, w, h, bgra, false));
        width = w;
        height = h;
        return S_OK;
    }
    void draw(Surface &dst, ID3D11PixelShader *ps, Surface &src, Surface *ink = nullptr)
    {
        auto ctx = core.context.Get();
        ctx->OMSetRenderTargets(1, dst.rtv.GetAddressOf(), nullptr);
        ctx->PSSetShader(ps, nullptr, 0);
        ID3D11ShaderResourceView *input[] = {src.srv.Get(), ink ? ink->srv.Get() : nullptr};
        ctx->PSSetShaderResources(0, 2, input);
        ctx->Draw(3, 0);
        ID3D11ShaderResourceView *none[] = {nullptr, nullptr};
        ctx->PSSetShaderResources(0, 2, none);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
    }
    ~Viewer()
    {
        if (core.context)
        {
            core.context->ClearState();
            core.context->Flush();
        }
    }
};
} // namespace

MC_API Viewer *__cdecl ViewCreate(HWND hwnd, int warp)
{
    auto v = std::unique_ptr<Viewer>(new (std::nothrow) Viewer);
    if (!v || FAILED(v->init(hwnd, warp != 0)))
        return nullptr;
    return v.release();
}
MC_API void __cdecl ViewDestroy(Viewer *v)
{
    delete v;
}
MC_API void __cdecl ViewDrop(Viewer *v, int index)
{
    if (v)
        v->tiles.erase(index);
}
MC_API HRESULT __cdecl ViewUpload(Viewer *v, int index, const void *p, int w, int h, int stride, int high, int mip)
{
    if (!v || !p || !validSize(w, h) || stride < w * (high ? 8 : 4))
        return E_INVALIDARG;
    Surface tex;
    TRY(tex.create(v->core, w, h, high ? DXGI_FORMAT_R16G16B16A16_UNORM : DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, false,
                   mip != 0));
    v->core.context->UpdateSubresource(tex.tex.Get(), 0, nullptr, p, stride, 0);
    if (mip)
        v->core.context->GenerateMips(tex.srv.Get());
    try
    {
        v->tiles.insert_or_assign(index, std::move(tex));
    }
    catch (...)
    {
        return E_OUTOFMEMORY;
    }
    return v->core.device->GetDeviceRemovedReason();
}
MC_API HRESULT __cdecl ViewBegin(Viewer *v, int w, int h)
{
    if (!v || !validSize(w, h))
        return E_INVALIDARG;
    TRY(v->resize(w, h));
    auto &c = v->core;
    auto ctx = c.context.Get();
    const float clear[] = {0, 0, 0, 0};
    ctx->ClearRenderTargetView(v->hdr.rtv.Get(), clear);
    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    ctx->RSSetViewports(1, &vp);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(c.vertex.Get(), nullptr, 0);
    ctx->PSSetSamplers(0, 1, c.sampler.GetAddressOf());
    ctx->PSSetConstantBuffers(0, 1, c.constants.GetAddressOf());
    return S_OK;
}
MC_API HRESULT __cdecl ViewLayer(Viewer *v, int index, const float *args)
{
    if (!v || !args || !v->width || !v->tiles.count(index))
        return E_INVALIDARG;
    D3D11_RECT box{LONG(std::floor(args[4])), LONG(std::floor(args[5])), LONG(std::ceil(args[6])),
                   LONG(std::ceil(args[7]))};
    v->core.context->RSSetState(v->core.scissors.Get());
    v->core.context->RSSetScissorRects(1, &box);
    v->core.context->UpdateSubresource(v->core.constants.Get(), 0, nullptr, args, 0, 0);
    v->draw(v->hdr, v->layer.Get(), v->tiles.at(index));
    return S_OK;
}
MC_API HRESULT __cdecl ViewPanorama(Viewer *v, int index, const PanoramaParams *args)
{
    if (!v || !args || !v->width)
        return E_INVALIDARG;
    TRY(v->panoramaStatus);
    auto tile = v->tiles.find(index);
    if (tile == v->tiles.end())
        return E_INVALIDARG;
    const auto &rect = args->dest;
    const auto &clip = args->bounds;
    const float left = std::max({0.f, rect[0], clip[0]});
    const float top = std::max({0.f, rect[1], clip[1]});
    const float right = std::min({float(v->width), rect[0] + rect[2], clip[2]});
    const float bottom = std::min({float(v->height), rect[1] + rect[3], clip[3]});
    if (!(left < right && top < bottom))
        return S_OK;
    D3D11_RECT box{LONG(std::floor(left)), LONG(std::floor(top)), LONG(std::ceil(right)), LONG(std::ceil(bottom))};
    auto ctx = v->core.context.Get();
    ctx->RSSetState(v->core.scissors.Get());
    ctx->RSSetScissorRects(1, &box);
    ctx->PSSetSamplers(1, 1, (args->options[1] ? v->panoramaWrap : v->panoramaClamp).GetAddressOf());
    ctx->PSSetConstantBuffers(1, 1, v->panoramaConstants.GetAddressOf());
    ctx->UpdateSubresource(v->panoramaConstants.Get(), 0, nullptr, args, 0, 0);
    v->draw(v->hdr, v->panorama.Get(), tile->second);
    return v->core.device->GetDeviceRemovedReason();
}
// Construct the same integer overview as the committed TIFF, then let the
// ordinary layer sampler handle fractional DPI, fitting and magnification.
MC_API HRESULT __cdecl ViewFramed(Viewer *v, int index, const PanoramaParams *args, const float *display, int detail)
{
    if (!v || !args || !display || !v->width || !v->tiles.count(index) || (detail && !v->tiles.count(detail)))
        return E_INVALIDARG;
    TRY(v->panoramaStatus);
    const int w = int(args->dest[2]), h = int(args->dest[3]);
    if (!validSize(w, h) || 1LL * w * h > 8192LL * 1024)
        return E_INVALIDARG;
    auto &c = v->core;
    if (w != v->framedWidth || h != v->framedHeight)
    {
        Surface next;
        TRY(next.create(c, w, h, DXGI_FORMAT_R16G16B16A16_UNORM, true, true));
        v->framed = std::move(next);
        v->framedWidth = w;
        v->framedHeight = h;
    }
    auto ctx = c.context.Get();
    const float zero[4]{};
    ctx->ClearRenderTargetView(v->framed.rtv.Get(), zero);
    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    ctx->RSSetViewports(1, &vp);
    ctx->RSSetState(nullptr);
    ctx->PSSetSamplers(1, 1, (args->options[1] ? v->panoramaWrap : v->panoramaClamp).GetAddressOf());
    ctx->PSSetConstantBuffers(1, 1, v->panoramaConstants.GetAddressOf());
    ctx->UpdateSubresource(v->panoramaConstants.Get(), 0, nullptr, args, 0, 0);
    v->draw(v->framed, v->panorama.Get(), v->tiles.at(index), detail ? &v->tiles.at(detail) : nullptr);
    if (args->rotation[0][3] == 6.f)
        return c.device->GetDeviceRemovedReason();
    ctx->GenerateMips(v->framed.srv.Get());
    vp.Width = float(v->width);
    vp.Height = float(v->height);
    ctx->RSSetViewports(1, &vp);
    ctx->UpdateSubresource(c.constants.Get(), 0, nullptr, display, 0, 0);
    v->draw(v->hdr, v->layer.Get(), v->framed);
    return c.device->GetDeviceRemovedReason();
}
MC_API HRESULT __cdecl ViewPresent(Viewer *v, const void *ink, int stride, float checkerSize)
{
    if (!v || !v->width || !ink || stride < v->width * 4)
        return E_INVALIDARG;
    auto ctx = v->core.context.Get();
    ctx->RSSetState(nullptr);
    const float params[16] = {checkerSize > 0 ? checkerSize : 16.f};
    ctx->UpdateSubresource(v->core.constants.Get(), 0, nullptr, params, 0, 0);
    ctx->UpdateSubresource(v->overlay.tex.Get(), 0, nullptr, ink, stride, 0);
    v->draw(v->output, v->finish.Get(), v->hdr, &v->overlay);
    if (v->chain)
    {
        ctx->CopyResource(v->back.Get(), v->output.tex.Get());
        TRY(v->chain->Present(0, 0));
    }
    return v->core.device->GetDeviceRemovedReason();
}
MC_API HRESULT __cdecl ViewRead(Viewer *v, void *dest, int w, int h, int stride, int linear)
{
    const bool raw = linear == 2;
    if (!v || !dest || w != (raw ? v->framedWidth : v->width) || h != (raw ? v->framedHeight : v->height)
        || w <= 0 || stride < w * (linear ? 8 : 4))
        return E_INVALIDARG;
    auto tex = (raw ? v->framed : linear ? v->hdr : v->output).tex.Get();
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    td.BindFlags = 0;
    td.MipLevels = 1;
    td.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> staging;
    TRY(v->core.device->CreateTexture2D(&td, nullptr, &staging));
    auto ctx = v->core.context.Get();
    ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, tex, 0, nullptr);
    D3D11_MAPPED_SUBRESOURCE r{};
    TRY(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &r));
    for (int y = 0; y < h; y++)
        std::memcpy(static_cast<char *>(dest) + y * stride, static_cast<char *>(r.pData) + y * r.RowPitch,
                    w * (linear ? 8 : 4));
    ctx->Unmap(staging.Get(), 0);
    return S_OK;
}
