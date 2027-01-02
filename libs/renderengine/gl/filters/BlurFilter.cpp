/*
 * Copyright 2020 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#undef LOG_TAG
#define LOG_TAG "RenderEngine"
#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "BlurFilter.h"

#include <android-base/stringprintf.h>
#include <cutils/properties.h>
#include <log/log.h>
#include <utils/Trace.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

namespace android {
namespace renderengine {
namespace gl {

using base::StringAppendF;

namespace {

constexpr GLfloat kQuadInterleaved[16] = {
    -1.0f, -1.0f,  0.0f, 0.0f,
     1.0f, -1.0f,  1.0f, 0.0f,
    -1.0f,  1.0f,  0.0f, 1.0f,
     1.0f,  1.0f,  1.0f, 1.0f,
};

constexpr int64_t kPropRefreshIntervalNs = 250000000LL;
constexpr float kDegradeThresholdMs = 8.0f;
// Restore chroma lost to downsampling, keeping the fast and region paths in sync.
constexpr float kGlassChromaBoost = 0.34f;
constexpr float kRecoverThresholdMs = 4.5f;

const char* kQuadVertexShader = R"(
    attribute vec2 aPosition;
    attribute vec2 aUv;
    varying vec2 vUv;
    void main() {
        vUv = aUv;
        gl_Position = vec4(aPosition, 0.0, 1.0);
    }
)";

const char* kDownsample4FragShader = R"(
    precision mediump float;
    uniform sampler2D uTexture;
    uniform vec2 uTexelOffset;
    varying vec2 vUv;
    void main() {
        vec4 sum = texture2D(uTexture, vUv + vec2(-0.5, -0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2( 0.5, -0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2(-0.5,  0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2( 0.5,  0.5) * uTexelOffset);
        gl_FragColor = sum * 0.25;
    }
)";

const char* kDownsample5FragShader = R"(
    precision mediump float;
    uniform sampler2D uTexture;
    uniform vec2 uTexelOffset;
    varying vec2 vUv;
    void main() {
        vec4 sum = texture2D(uTexture, vUv) * 4.0;
        sum += texture2D(uTexture, vUv + vec2(-0.5, -0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2( 0.5, -0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2(-0.5,  0.5) * uTexelOffset);
        sum += texture2D(uTexture, vUv + vec2( 0.5,  0.5) * uTexelOffset);
        gl_FragColor = sum * 0.125;
    }
)";

const char* kHeptagonUpFragShader = R"(
    precision mediump float;
    uniform sampler2D uTexture;
    uniform vec2 uTexelSize;
    uniform float uBlurOffset;
    varying vec2 vUv;
    void main() {
        vec2 stepUv = uTexelSize * uBlurOffset;
        vec4 sum = texture2D(uTexture, vUv);
        sum += texture2D(uTexture, vUv + vec2( 1.000000,  0.000000) * stepUv);
        sum += texture2D(uTexture, vUv + vec2( 0.623490,  0.781831) * stepUv);
        sum += texture2D(uTexture, vUv + vec2(-0.222521,  0.974928) * stepUv);
        sum += texture2D(uTexture, vUv + vec2(-0.900969,  0.433884) * stepUv);
        sum += texture2D(uTexture, vUv + vec2(-0.900969, -0.433884) * stepUv);
        sum += texture2D(uTexture, vUv + vec2(-0.222521, -0.974928) * stepUv);
        sum += texture2D(uTexture, vUv + vec2( 0.623490, -0.781831) * stepUv);
        gl_FragColor = sum * 0.125;
    }
)";

const char* kFastCompositeFragShader = R"(
    precision mediump float;
    uniform sampler2D uBlurTex;
    uniform float uSaturation;
    varying vec2 vUv;
    void main() {
        vec4 c = texture2D(uBlurTex, vUv);
        if (uSaturation > 1.001) {
            float luma = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
            c.rgb = clamp(mix(vec3(luma), c.rgb, uSaturation), 0.0, 1.0);
        }
        gl_FragColor = vec4(c.rgb, 1.0);
    }
)";

// The flat middle of a glass region. Has to match kCompositeFragShader away from the edge.
const char* kInteriorFragShader = R"(
    precision mediump float;
    uniform sampler2D uBlurTex;
    uniform highp vec2 uTop;
    uniform vec2 uParam;
    varying highp vec2 vUv;
    void main() {
        vec3 c = texture2D(uBlurTex, vUv).rgb;
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float vivid = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float room = (1.0 - smoothstep(0.2, 0.85, vivid)) * (1.0 - smoothstep(0.75, 0.98, luma));
        c = (1.0 - 0.12 * luma) * mix(vec3(luma), c, 1.0 + 0.45 * mix(0.3, 1.0, room));
        if (uParam.y > 0.5) {
            c = mix(c, vec3(1.0), 0.10 * (1.0 - smoothstep(0.35, 0.75, luma)));
        } else {
            float top = clamp(uTop.x - vUv.y * uTop.y, 0.0, 1.0);
            c += vec3(0.01375 * top * top);
        }
        gl_FragColor = vec4(clamp(c, 0.0, 1.0) * uParam.x, uParam.x);
    }
)";

const char* kCompositeFragShader = R"(
    precision highp float;
    uniform sampler2D uMixTex;
    uniform sampler2D uBlurTex;
    uniform vec2 uResolution;
    uniform vec4 uRect;
    uniform vec4 uRadii;
    uniform float uAlpha;
    uniform float uMode;
    uniform float uRefraction;
    uniform float uSaturation;
    uniform float uTile;
    varying vec2 vUv;

    void main() {
        vec2 halfSize = max(vec2(0.5), (uRect.zw - uRect.xy) * 0.5);
        vec2 rel = gl_FragCoord.xy - (uRect.zw + uRect.xy) * 0.5;
        vec2 rr = rel.x > 0.0 ? uRadii.yz : uRadii.xw;
        float radius = clamp(rel.y > 0.0 ? rr.y : rr.x, 0.0, min(halfSize.x, halfSize.y));
        vec2 q = abs(rel) - halfSize + radius;
        vec2 outside = max(q, vec2(0.0));
        float corner = length(outside);
        float dist = corner + min(max(q.x, q.y), 0.0) - radius;
        float effAlpha = (1.0 - smoothstep(-0.8, 0.8, dist)) * uAlpha;
        if (uMode > 0.5 && effAlpha <= 0.002) discard;

        vec2 offset = vec2(0.0);
        float shine = 0.0;
        float slope = 0.0;
        if (uRefraction > 0.0 && effAlpha > 0.0) {
            // Glasmio lens profile (Apache-2.0), Luma material, Kyant rounded normals.
            float dp = clamp(min(uResolution.x, uResolution.y) / 411.0, 1.0, 4.0);
            vec2 axis = q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
            vec2 normal = sign(rel) * (corner > 0.001 ? outside / corner : axis);
            float u = clamp(-dist / (10.0 * dp), 0.0, 1.0);
            float bend = (1.0 - sqrt(u * (2.0 - u))) * 7.0 * dp * uRefraction;
            offset = normal * bend / uResolution;
            float light = dot(normal, vec2(-0.6, -0.8));
            float spec = 0.55 * max(light, 0.0) + 0.24 * max(-light, 0.0);
            float rim = 1.0 - smoothstep(0.35, 1.05, abs(dist / dp + 0.45));
            float inner = 0.07 * exp(-abs(dist / dp + 2.2) / 1.4);
            float top = clamp(1.0 - (rel.y + halfSize.y) / (1.04 * halfSize.y), 0.0, 1.0);
            shine = 0.65 * rim * (0.06 + spec)
                    + 0.5 * (inner * max(light, 0.0) + 0.055 * top * top);
            if (uTile > 0.5) {
                // Controls and cards: lens, dispersion and two-lobe light of Liquid-Glass-Android
                // (Copyright (c) 2025-2026 pandadog, MIT), ported from AGSL to GLES 2.
                float shortSide = min(halfSize.x, halfSize.y);
                float bevel = min(18.0 * dp, shortSide * 0.62);
                float t = clamp(-dist / max(bevel, 1.0), 0.0, 1.0);
                float k = 1.0 + 4.0 * t;
                slope = (1.0 / (k * k) - 0.04) / 0.96;
                float refr = min(15.0 * dp, shortSide * 0.55);
                offset = normal * (slope * refr) / uResolution;
                float facing = dot(normal, vec2(-0.866, -0.5));
                float lobeF = pow(max(facing, 0.0), 4.5);
                float lobeB = pow(max(-facing, 0.0), 4.5);
                float band = clamp(bevel * 0.3, 2.0, 6.0 * dp);
                float glow = clamp((-dist - 1.0) * 0.5, 0.0, 1.0)
                        * pow(clamp(1.0 - (-dist - 3.0) / band, 0.0, 1.0), 1.5);
                float hair = clamp(1.0 - abs(dist + 1.0) * 0.5, 0.0, 1.0);
                shine = 2.0 * (hair * (0.10 + 0.55 * (lobeF + lobeB)) + glow * 0.12 * lobeF);
            }
        }

        vec2 uv = vUv - offset;
        vec4 blurred = texture2D(uBlurTex, uv);
        if (uRefraction > 0.0 && uMode > 0.5) {
            if (dot(offset, offset) > 0.0) {
                vec2 spread = offset * (uTile > 0.5 ? 0.22 * slope : 0.30 * 0.18);
                blurred.r = texture2D(uBlurTex, uv + spread).r;
                blurred.b = texture2D(uBlurTex, uv - spread).b;
            }
            float luma = dot(blurred.rgb, vec3(0.2126, 0.7152, 0.0722));
            float gain = 1.0 - 0.12 * luma;
            // Vibrancy: dull colours gain the most, strong or very bright ones are protected.
            float vivid = max(blurred.r, max(blurred.g, blurred.b))
                    - min(blurred.r, min(blurred.g, blurred.b));
            float room = (1.0 - smoothstep(0.2, 0.85, vivid)) * (1.0 - smoothstep(0.75, 0.98, luma));
            blurred.rgb = gain * mix(vec3(luma), blurred.rgb, 1.0 + 0.45 * mix(0.3, 1.0, room));
            // Adaptive tint: glass over something dark is lifted so that it stays visible.
            if (uTile > 0.5) {
                blurred.rgb = mix(blurred.rgb, vec3(1.0), 0.10 * (1.0 - smoothstep(0.35, 0.75, luma)));
            }
        } else if (uSaturation > 1.001) {
            float luma = dot(blurred.rgb, vec3(0.2126, 0.7152, 0.0722));
            blurred.rgb = mix(vec3(luma), blurred.rgb, uSaturation);
        }
        blurred.rgb = clamp(blurred.rgb + vec3(0.50 * shine), 0.0, 1.0);

        if (uMode > 0.5) {
            gl_FragColor = vec4(blurred.rgb * effAlpha, effAlpha);
        } else if (effAlpha >= 0.996) {
            gl_FragColor = vec4(blurred.rgb, 1.0);
        } else {
            vec4 sharp = texture2D(uMixTex, vUv);
            gl_FragColor = mix(sharp, blurred, effAlpha);
        }
    }
)";

const char* kBlitFragShader = R"(
    precision mediump float;
    uniform sampler2D uTexture;
    varying vec2 vUv;
    void main() {
        gl_FragColor = texture2D(uTexture, vUv);
    }
)";

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
}

} // namespace

BlurFilter::BlurFilter() {
    mInitialized = initShaders();
    refreshRuntimeConfigIfNeeded();
    if (!mInitialized) {
        ALOGE("BlurFilter: failed to compile GLES blur shaders; background blur disabled");
    } else {
        ALOGI("BlurFilter: initialized KawaseBlurDualFilterV2 GLES pipeline (1/4x-1/8x TBDR)");
    }
}

BlurFilter::~BlurFilter() {
    destroyAllRenderTargets();
    if (mQuadVbo != 0) {
        glDeleteBuffers(1, &mQuadVbo);
        mQuadVbo = 0;
    }
}

bool BlurFilter::initShaders() {
    if (!mDownsample4Program.compile(kQuadVertexShader, kDownsample4FragShader) ||
        !mDownsample5Program.compile(kQuadVertexShader, kDownsample5FragShader) ||
        !mHeptagonUpProgram.compile(kQuadVertexShader, kHeptagonUpFragShader) ||
        !mFastCompositeProgram.compile(kQuadVertexShader, kFastCompositeFragShader) ||
        !mInteriorProgram.compile(kQuadVertexShader, kInteriorFragShader) ||
        !mCompositeProgram.compile(kQuadVertexShader, kCompositeFragShader) ||
        !mBlitProgram.compile(kQuadVertexShader, kBlitFragShader)) {
        return false;
    }

    glGenBuffers(1, &mQuadVbo);
    glBindBuffer(GL_ARRAY_BUFFER, mQuadVbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kQuadInterleaved), kQuadInterleaved, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    mDs4PosLoc = mDownsample4Program.getAttributeLocation("aPosition");
    mDs4UvLoc = mDownsample4Program.getAttributeLocation("aUv");
    mDs4TexLoc = mDownsample4Program.getUniformLocation("uTexture");
    mDs4TexelLoc = mDownsample4Program.getUniformLocation("uTexelOffset");

    mDs5PosLoc = mDownsample5Program.getAttributeLocation("aPosition");
    mDs5UvLoc = mDownsample5Program.getAttributeLocation("aUv");
    mDs5TexLoc = mDownsample5Program.getUniformLocation("uTexture");
    mDs5TexelLoc = mDownsample5Program.getUniformLocation("uTexelOffset");

    mHepPosLoc = mHeptagonUpProgram.getAttributeLocation("aPosition");
    mHepUvLoc = mHeptagonUpProgram.getAttributeLocation("aUv");
    mHepTexLoc = mHeptagonUpProgram.getUniformLocation("uTexture");
    mHepTexelLoc = mHeptagonUpProgram.getUniformLocation("uTexelSize");
    mHepOffsetLoc = mHeptagonUpProgram.getUniformLocation("uBlurOffset");

    mFastPosLoc = mFastCompositeProgram.getAttributeLocation("aPosition");
    mFastUvLoc = mFastCompositeProgram.getAttributeLocation("aUv");
    mFastBlurTexLoc = mFastCompositeProgram.getUniformLocation("uBlurTex");
    mFastSatLoc = mFastCompositeProgram.getUniformLocation("uSaturation");

    mInPosLoc = mInteriorProgram.getAttributeLocation("aPosition");
    mInUvLoc = mInteriorProgram.getAttributeLocation("aUv");
    mInTexLoc = mInteriorProgram.getUniformLocation("uBlurTex");
    mInTopLoc = mInteriorProgram.getUniformLocation("uTop");
    mInParamLoc = mInteriorProgram.getUniformLocation("uParam");

    mCmpPosLoc = mCompositeProgram.getAttributeLocation("aPosition");
    mCmpUvLoc = mCompositeProgram.getAttributeLocation("aUv");
    mCmpMixTexLoc = mCompositeProgram.getUniformLocation("uMixTex");
    mCmpBlurTexLoc = mCompositeProgram.getUniformLocation("uBlurTex");
    mCmpResLoc = mCompositeProgram.getUniformLocation("uResolution");
    mCmpRectLoc = mCompositeProgram.getUniformLocation("uRect");
    mCmpRadiiLoc = mCompositeProgram.getUniformLocation("uRadii");
    mCmpAlphaLoc = mCompositeProgram.getUniformLocation("uAlpha");
    mCmpModeLoc = mCompositeProgram.getUniformLocation("uMode");
    mCmpRefractLoc = mCompositeProgram.getUniformLocation("uRefraction");
    mCmpSatLoc = mCompositeProgram.getUniformLocation("uSaturation");
    mCmpTileLoc = mCompositeProgram.getUniformLocation("uTile");

    mBlitPosLoc = mBlitProgram.getAttributeLocation("aPosition");
    mBlitUvLoc = mBlitProgram.getAttributeLocation("aUv");
    mBlitTexLoc = mBlitProgram.getUniformLocation("uTexture");

    return true;
}

void BlurFilter::refreshRuntimeConfigIfNeeded() {
    const int64_t now = nowNs();
    if (mLastPropCheckNs != 0 && (now - mLastPropCheckNs) < kPropRefreshIntervalNs) {
        return;
    }
    mLastPropCheckNs = now;

    char buf[PROPERTY_VALUE_MAX];
    property_get("debug.glass.enabled", buf, "");
    if (buf[0] != '\0') {
        mConfig.enabled = (std::atoi(buf) != 0);
    } else {
        property_get("persist.sys.glass.enabled", buf, "1");
        mConfig.enabled = (std::atoi(buf) != 0);
    }

    property_get("debug.glass.quality", buf, "");
    if (buf[0] == '\0') {
        property_get("persist.sys.glass.quality", buf, "1");
    }
    mConfig.quality = std::clamp(std::atoi(buf), 0, 2);

    property_get("debug.glass.blur_radius", buf, "");
    if (buf[0] == '\0') {
        property_get("persist.sys.glass.blur_radius", buf, "0");
    }
    mConfig.maxRadiusOverride = std::clamp(std::atoi(buf), 0, static_cast<int>(kMaxBlurRadius));

    property_get("debug.glass.refraction", buf, "");
    if (buf[0] == '\0') {
        property_get("persist.sys.glass.refraction", buf, "1");
    }
    mConfig.refractionEnabled = (std::atoi(buf) != 0);

    if (mAvgBlurTimeMs < kRecoverThresholdMs) {
        mActiveQuality = mConfig.quality;
    } else if (mActiveQuality > mConfig.quality) {
        mActiveQuality = mConfig.quality;
    }
}

bool BlurFilter::isRuntimeEnabled() {
    if (!mInitialized) {
        return false;
    }
    refreshRuntimeConfigIfNeeded();
    return mConfig.enabled;
}

bool BlurFilter::allocateTarget(RenderTarget& rt, uint32_t w, uint32_t h) {
    rt.width = std::max<uint32_t>(1, w);
    rt.height = std::max<uint32_t>(1, h);
    glGenTextures(1, &rt.texture);
    glBindTexture(GL_TEXTURE_2D, rt.texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, static_cast<GLsizei>(rt.width),
                 static_cast<GLsizei>(rt.height), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    glGenFramebuffers(1, &rt.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, rt.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt.texture, 0);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        ALOGE("BlurFilter: incomplete FBO (%ux%u): 0x%x", rt.width, rt.height, status);
        return false;
    }
    return true;
}

void BlurFilter::destroyRenderTarget(RenderTarget& rt) {
    if (rt.fbo != 0) {
        glDeleteFramebuffers(1, &rt.fbo);
        rt.fbo = 0;
    }
    if (rt.texture != 0) {
        glDeleteTextures(1, &rt.texture);
        rt.texture = 0;
    }
    rt.width = 0;
    rt.height = 0;
}

void BlurFilter::destroyTargetSet(TargetSet& ts) {
    destroyRenderTarget(ts.mixTarget);
    destroyRenderTarget(ts.quarterTargetA);
    destroyRenderTarget(ts.eighthTarget);
    destroyRenderTarget(ts.quarterTargetB);
    ts.displayWidth = 0;
    ts.displayHeight = 0;
    ts.lastUsedSeq = 0;
}

void BlurFilter::destroyAllRenderTargets() {
    for (size_t i = 0; i < kTargetSlots; ++i) {
        destroyTargetSet(mTargetSets[i]);
    }
    mActiveSlot = 0;
}

int BlurFilter::findTargetSlot(uint32_t width, uint32_t height) const {
    if (width == 0 || height == 0) return -1;
    for (size_t i = 0; i < kTargetSlots; ++i) {
        const TargetSet& ts = mTargetSets[i];
        if (ts.displayWidth == width && ts.displayHeight == height &&
            ts.quarterTargetA.fbo != 0 && ts.eighthTarget.fbo != 0 && ts.quarterTargetB.fbo != 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

bool BlurFilter::activateSlot(size_t slot, uint32_t radius, bool directQuarterCapture) {
    if (!mInitialized || slot >= kTargetSlots) return false;
    TargetSet& ts = mTargetSets[slot];
    if (ts.quarterTargetB.texture == 0 || (!directQuarterCapture && ts.mixTarget.texture == 0)) {
        return false;
    }
    mActiveSlot = slot;
    ts.lastUsedSeq = ++mSlotSeq;
    uint32_t cap = mConfig.maxRadiusOverride > 0
            ? static_cast<uint32_t>(mConfig.maxRadiusOverride)
            : kMaxBlurRadius;
    mRequestedRadius = std::min(radius, cap);
    mEffectiveRadius = mRequestedRadius;
    mDirectQuarterCapture = directQuarterCapture;
    return true;
}

bool BlurFilter::ensureRenderTargets(uint32_t width, uint32_t height, bool needMixTarget) {
    if (width == 0 || height == 0) {
        return false;
    }
    int slot = findTargetSlot(width, height);
    if (slot < 0) {
        size_t chosen = 0;
        for (size_t i = 0; i < kTargetSlots; ++i) {
            if (mTargetSets[i].displayWidth == 0) {
                chosen = i;
                break;
            }
            if (mTargetSets[i].lastUsedSeq < mTargetSets[chosen].lastUsedSeq) {
                chosen = i;
            }
        }
        TargetSet& ts = mTargetSets[chosen];
        destroyTargetSet(ts);
        ++mTargetReallocCount;

        const uint32_t quarterW = std::max<uint32_t>(1, width / 4);
        const uint32_t quarterH = std::max<uint32_t>(1, height / 4);
        const uint32_t eighthW = std::max<uint32_t>(1, width / 8);
        const uint32_t eighthH = std::max<uint32_t>(1, height / 8);

        if (!allocateTarget(ts.quarterTargetA, quarterW, quarterH) ||
            !allocateTarget(ts.eighthTarget, eighthW, eighthH) ||
            !allocateTarget(ts.quarterTargetB, quarterW, quarterH)) {
            destroyTargetSet(ts);
            return false;
        }
        ts.displayWidth = width;
        ts.displayHeight = height;
        slot = static_cast<int>(chosen);
    }

    mActiveSlot = static_cast<size_t>(slot);
    TargetSet& ts = mTargetSets[mActiveSlot];
    ts.lastUsedSeq = ++mSlotSeq;

    if (needMixTarget && ts.mixTarget.fbo == 0) {
        if (!allocateTarget(ts.mixTarget, width, height)) {
            destroyRenderTarget(ts.mixTarget);
            return false;
        }
    }
    return true;
}

void BlurFilter::drawFullscreenQuad(GLint posLoc, GLint uvLoc) const {
    glBindBuffer(GL_ARRAY_BUFFER, mQuadVbo);
    const GLsizei stride = 4 * static_cast<GLsizei>(sizeof(GLfloat));
    if (posLoc >= 0) {
        glEnableVertexAttribArray(static_cast<GLuint>(posLoc));
        glVertexAttribPointer(static_cast<GLuint>(posLoc), 2, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<const void*>(0));
    }
    if (uvLoc >= 0) {
        glEnableVertexAttribArray(static_cast<GLuint>(uvLoc));
        glVertexAttribPointer(static_cast<GLuint>(uvLoc), 2, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<const void*>(2 * sizeof(GLfloat)));
    }
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    if (posLoc >= 0) {
        glDisableVertexAttribArray(static_cast<GLuint>(posLoc));
    }
    if (uvLoc >= 0) {
        glDisableVertexAttribArray(static_cast<GLuint>(uvLoc));
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

status_t BlurFilter::setAsDrawTarget(const DisplaySettings& display, uint32_t radius,
                                     bool directQuarterCapture) {
    ATRACE_CALL();
    if (!mInitialized) {
        return INVALID_OPERATION;
    }
    const uint32_t width = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getWidth()));
    const uint32_t height = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getHeight()));
    if (!ensureRenderTargets(width, height, !directQuarterCapture)) {
        return NO_MEMORY;
    }

    uint32_t cap = mConfig.maxRadiusOverride > 0
            ? static_cast<uint32_t>(mConfig.maxRadiusOverride)
            : kMaxBlurRadius;
    mRequestedRadius = std::min(radius, cap);
    mEffectiveRadius = mRequestedRadius;
    mDirectQuarterCapture = directQuarterCapture;

    const RenderTarget& target = mDirectQuarterCapture ? mTargetSets[mActiveSlot].quarterTargetA : mTargetSets[mActiveSlot].mixTarget;
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, static_cast<GLsizei>(target.width), static_cast<GLsizei>(target.height));
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    return NO_ERROR;
}

status_t BlurFilter::prepare(uint32_t radius) {
    mEffectiveRadius = std::min(mRequestedRadius, radius);
    ATRACE_CALL();
    if (!mInitialized || mTargetSets[mActiveSlot].quarterTargetA.fbo == 0 || mEffectiveRadius == 0) {
        return NO_ERROR;
    }

    const int64_t tStart = nowNs();

    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glActiveTexture(GL_TEXTURE0);

    const float radiusF = static_cast<float>(mEffectiveRadius);
    const float stepScale = std::clamp(radiusF / 16.0f, 0.25f, 3.0f);

    if (!mDirectQuarterCapture && mTargetSets[mActiveSlot].mixTarget.texture != 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, mTargetSets[mActiveSlot].quarterTargetA.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetA.width),
                   static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetA.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mDownsample4Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].mixTarget.texture);
        glUniform1i(mDs4TexLoc, 0);
        glUniform2f(mDs4TexelLoc,
                    (2.0f / static_cast<float>(mTargetSets[mActiveSlot].mixTarget.width)) * std::min(stepScale, 1.5f),
                    (2.0f / static_cast<float>(mTargetSets[mActiveSlot].mixTarget.height)) * std::min(stepScale, 1.5f));
        drawFullscreenQuad(mDs4PosLoc, mDs4UvLoc);
    }

    // Pass 1: 1/4x -> 1/8x (5-tap weighted diamond downsample)
    glBindFramebuffer(GL_FRAMEBUFFER, mTargetSets[mActiveSlot].eighthTarget.fbo);
    glViewport(0, 0, static_cast<GLsizei>(mTargetSets[mActiveSlot].eighthTarget.width),
               static_cast<GLsizei>(mTargetSets[mActiveSlot].eighthTarget.height));
    glClear(GL_COLOR_BUFFER_BIT);
    mDownsample5Program.useProgram();
    glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].quarterTargetA.texture);
    glUniform1i(mDs5TexLoc, 0);
    glUniform2f(mDs5TexelLoc,
                (1.5f / static_cast<float>(mTargetSets[mActiveSlot].quarterTargetA.width)) * std::min(stepScale, 2.0f),
                (1.5f / static_cast<float>(mTargetSets[mActiveSlot].quarterTargetA.height)) * std::min(stepScale, 2.0f));
    drawFullscreenQuad(mDs5PosLoc, mDs5UvLoc);

    // Keep the first, gentler blur for glass. Quarter A is no longer
    // sampled after downsampling. Only the final, wider pass writes B.
    if ((mActiveQuality >= 2 && mEffectiveRadius > 32) ||
        (mActiveQuality >= 1 && mEffectiveRadius > 64)) {
        glBindFramebuffer(GL_FRAMEBUFFER, mTargetSets[mActiveSlot].quarterTargetA.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetA.width),
                   static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetA.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mHeptagonUpProgram.useProgram();
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].eighthTarget.texture);
        glUniform1i(mHepTexLoc, 0);
        glUniform2f(mHepTexelLoc, 1.0f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.width),
                    1.0f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.height));
        glUniform1f(mHepOffsetLoc, stepScale * 0.75f);
        drawFullscreenQuad(mHepPosLoc, mHepUvLoc);

        glBindFramebuffer(GL_FRAMEBUFFER, mTargetSets[mActiveSlot].eighthTarget.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mTargetSets[mActiveSlot].eighthTarget.width),
                   static_cast<GLsizei>(mTargetSets[mActiveSlot].eighthTarget.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mDownsample4Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].quarterTargetA.texture);
        glUniform1i(mDs4TexLoc, 0);
        glUniform2f(mDs4TexelLoc,
                    (1.5f / static_cast<float>(mTargetSets[mActiveSlot].quarterTargetA.width)) * stepScale,
                    (1.5f / static_cast<float>(mTargetSets[mActiveSlot].quarterTargetA.height)) * stepScale);
        drawFullscreenQuad(mDs4PosLoc, mDs4UvLoc);
    }

    // Pass 2: 1/8x -> 1/4x (8-tap unit regular heptagon upsample)
    glBindFramebuffer(GL_FRAMEBUFFER, mTargetSets[mActiveSlot].quarterTargetB.fbo);
    glViewport(0, 0, static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetB.width),
               static_cast<GLsizei>(mTargetSets[mActiveSlot].quarterTargetB.height));
    glClear(GL_COLOR_BUFFER_BIT);
    if (mActiveQuality == 0) {
        mDownsample5Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].eighthTarget.texture);
        glUniform1i(mDs5TexLoc, 0);
        glUniform2f(mDs5TexelLoc,
                    (1.25f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.width)) * stepScale,
                    (1.25f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.height)) * stepScale);
        drawFullscreenQuad(mDs5PosLoc, mDs5UvLoc);
    } else {
        mHeptagonUpProgram.useProgram();
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].eighthTarget.texture);
        glUniform1i(mHepTexLoc, 0);
        glUniform2f(mHepTexelLoc, 1.0f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.width),
                    1.0f / static_cast<float>(mTargetSets[mActiveSlot].eighthTarget.height));
        glUniform1f(mHepOffsetLoc, stepScale * 1.10f);
        drawFullscreenQuad(mHepPosLoc, mHepUvLoc);
    }

    const float elapsedMs = static_cast<float>(nowNs() - tStart) / 1000000.0f;
    mBlurFrameCount++;
    mAvgBlurTimeMs = (mBlurFrameCount == 1) ? elapsedMs : (mAvgBlurTimeMs * 0.9f + elapsedMs * 0.1f);
    if (mAvgBlurTimeMs > kDegradeThresholdMs && mActiveQuality > 0) {
        mActiveQuality--;
        mDegradedFrameCount++;
    }
    return NO_ERROR;
}

FloatRect BlurFilter::flatInterior(const FloatRect& rectPx, const float radiiPx[4]) const {
    const float w = rectPx.right - rectPx.left, h = rectPx.bottom - rectPx.top;
    if (!mConfig.refractionEnabled || mActiveQuality < 1 || w <= 0.0f || h <= 0.0f) return FloatRect(0, 0, 0, 0);
    const float dp = std::clamp(static_cast<float>(std::min(mTargetSets[mActiveSlot].displayWidth, mTargetSets[mActiveSlot].displayHeight)) / 411.0f,
                                1.0f, 4.0f);
    const float half = std::min(w, h) * 0.5f;
    const bool tile = w < 0.97f * mTargetSets[mActiveSlot].displayWidth;
    const float band = tile ? std::max(std::min(18.0f * dp, half * 0.62f), 10.0f * dp) : 12.0f * dp;
    const float r = std::min(half, *std::max_element(radiiPx, radiiPx + 4));
    // Inside this inset even the corners are deeper than the band the lens works in.
    const float inset = std::ceil(std::max(band, r - (r - band) * 0.7071f)) + 1.0f;
    const FloatRect in(std::max(0.0f, std::ceil(rectPx.left + inset)),
                       std::max(0.0f, std::ceil(rectPx.top + inset)),
                       std::min(float(mTargetSets[mActiveSlot].displayWidth), std::floor(rectPx.right - inset)),
                       std::min(float(mTargetSets[mActiveSlot].displayHeight), std::floor(rectPx.bottom - inset)));
    if (in.right - in.left < 16.0f || in.bottom - in.top < 16.0f) return FloatRect(0, 0, 0, 0);
    return in;
}

void BlurFilter::drawScissored(float l, float t, float r, float b, GLint posLoc,
                               GLint uvLoc) const {
    l = std::max(l, 0.0f);
    t = std::max(t, 0.0f);
    r = std::min(r, float(mTargetSets[mActiveSlot].displayWidth));
    b = std::min(b, float(mTargetSets[mActiveSlot].displayHeight));
    if (!(r > l && b > t)) return;
    glScissor(GLint(l), GLint(t), GLsizei(r - l), GLsizei(b - t));
    drawFullscreenQuad(posLoc, uvLoc);
}

void BlurFilter::compositeRegion(const FloatRect& rectPx, const float radiiPx[4], float blurAlpha,
                                 float radiusNorm) {
    const FloatRect in = flatInterior(rectPx, radiiPx);
    if (in.right <= in.left) {
        compositeSingleRect(rectPx, radiiPx, blurAlpha, radiusNorm, false, nullptr);
        return;
    }
    compositeSingleRect(rectPx, radiiPx, blurAlpha, radiusNorm, false, &in);

    const float alpha = std::clamp(blurAlpha, 0.0f, 1.0f);
    const bool opaque = alpha >= 0.996f;
    if (opaque) glDisable(GL_BLEND);
    mInteriorProgram.useProgram();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,
                  mEffectiveRadius > 64 ? mTargetSets[mActiveSlot].quarterTargetA.texture : mTargetSets[mActiveSlot].quarterTargetB.texture);
    glUniform1i(mInTexLoc, 0);
    const float span = 0.52f * std::max(1.0f, rectPx.bottom - rectPx.top);
    glUniform2f(mInTopLoc, 1.0f + rectPx.top / span, static_cast<float>(mTargetSets[mActiveSlot].displayHeight) / span);
    glUniform2f(mInParamLoc, opaque ? 1.0f : alpha,
                rectPx.right - rectPx.left < 0.97f * mTargetSets[mActiveSlot].displayWidth ? 1.0f : 0.0f);
    drawScissored(in.left, in.top, in.right, in.bottom, mInPosLoc, mInUvLoc);
    if (opaque) glEnable(GL_BLEND);
}

void BlurFilter::blitBackdropTo(GLuint targetFbo, uint32_t width, uint32_t height,
                                const FloatRect* covered) {
    const GLuint srcTex = mDirectQuarterCapture ? mTargetSets[mActiveSlot].quarterTargetA.texture : mTargetSets[mActiveSlot].mixTarget.texture;
    if (!mInitialized || srcTex == 0) {
        return;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, targetFbo);
    glViewport(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    mBlitProgram.useProgram();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, srcTex);
    glUniform1i(mBlitTexLoc, 0);
    if (covered != nullptr && covered->right > covered->left) {
        // Glass is about to hide the middle, so only the rest needs the sharp picture.
        const float w = static_cast<float>(width), h = static_cast<float>(height);
        glEnable(GL_SCISSOR_TEST);
        drawScissored(0, 0, w, covered->top, mBlitPosLoc, mBlitUvLoc);
        drawScissored(0, covered->bottom, w, h, mBlitPosLoc, mBlitUvLoc);
        drawScissored(0, covered->top, covered->left, covered->bottom, mBlitPosLoc, mBlitUvLoc);
        drawScissored(covered->right, covered->top, w, covered->bottom, mBlitPosLoc, mBlitUvLoc);
        glDisable(GL_SCISSOR_TEST);
    } else {
        drawFullscreenQuad(mBlitPosLoc, mBlitUvLoc);
    }
    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glEnableVertexAttribArray(0);
}

void BlurFilter::compositeSingleRect(const FloatRect& rectPx, const float radiiPx[4],
                                     float blurAlpha, float radiusNorm,
                                     bool drawSharpOutside, const FloatRect* hole) {
    mCompositeProgram.useProgram();

    glActiveTexture(GL_TEXTURE0);
    // An intermediate pass blends in place. Never bind its attachment as a sampler.
    glBindTexture(GL_TEXTURE_2D, drawSharpOutside ? mTargetSets[mActiveSlot].mixTarget.texture : mTargetSets[mActiveSlot].quarterTargetA.texture);
    glUniform1i(mCmpMixTexLoc, 0);

    glActiveTexture(GL_TEXTURE1);
    // Never sample an unblurred capture for a region.
    const bool twoPassGlass = !drawSharpOutside &&
            mConfig.refractionEnabled && mActiveQuality >= 1 && mEffectiveRadius > 64;
    glBindTexture(GL_TEXTURE_2D, twoPassGlass ? mTargetSets[mActiveSlot].quarterTargetA.texture : mTargetSets[mActiveSlot].quarterTargetB.texture);
    glUniform1i(mCmpBlurTexLoc, 1);

    glUniform2f(mCmpResLoc, static_cast<float>(mTargetSets[mActiveSlot].displayWidth), static_cast<float>(mTargetSets[mActiveSlot].displayHeight));
    glUniform4f(mCmpRectLoc, rectPx.left, rectPx.top, rectPx.right, rectPx.bottom);
    glUniform4f(mCmpRadiiLoc, radiiPx[0], radiiPx[1], radiiPx[2], radiiPx[3]);
    glUniform1f(mCmpAlphaLoc, std::clamp(blurAlpha, 0.0f, 1.0f));
    glUniform1f(mCmpModeLoc, drawSharpOutside ? 0.0f : 1.0f);

    // A region narrower than the display is a control or a card, not a whole panel.
    const bool tile = !drawSharpOutside && rectPx.right - rectPx.left < 0.97f * mTargetSets[mActiveSlot].displayWidth;
    glUniform1f(mCmpTileLoc, tile ? 1.0f : 0.0f);
    const bool useGlassOptics = mConfig.refractionEnabled && mActiveQuality >= 1;
    glUniform1f(mCmpRefractLoc, useGlassOptics ? std::clamp(radiusNorm, 0.0f, 1.0f) : 0.0f);
    glUniform1f(mCmpSatLoc, useGlassOptics ? (1.0f + kGlassChromaBoost * std::clamp(radiusNorm, 0.0f, 1.0f)) : 1.0f);

    if (drawSharpOutside) {
        drawFullscreenQuad(mCmpPosLoc, mCmpUvLoc);
    } else {
        // The offscreen projection maps clip.top to GL y=0. Limit each
        // pass to its own pixels, including the one-pixel AA fringe.
        const float x = std::floor(rectPx.left - 1), y = std::floor(rectPx.top - 1);
        const float right = std::ceil(rectPx.right + 1), bottom = std::ceil(rectPx.bottom + 1);
        if (hole == nullptr) {
            drawScissored(x, y, right, bottom, mCmpPosLoc, mCmpUvLoc);
        } else {
            drawScissored(x, y, right, hole->top, mCmpPosLoc, mCmpUvLoc);
            drawScissored(x, hole->bottom, right, bottom, mCmpPosLoc, mCmpUvLoc);
            drawScissored(x, hole->top, hole->left, hole->bottom, mCmpPosLoc, mCmpUvLoc);
            drawScissored(hole->right, hole->top, right, hole->bottom, mCmpPosLoc, mCmpUvLoc);
        }
    }

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0);
}

status_t BlurFilter::render(GLuint targetFbo, const DisplaySettings& display,
                            const LayerSettings& layer, bool last) {
    ATRACE_CALL();
    if (!mInitialized || mTargetSets[mActiveSlot].quarterTargetB.texture == 0) {
        return INVALID_OPERATION;
    }

    const uint32_t outW = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getWidth()));
    const uint32_t outH = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getHeight()));

    if (!last) ++mIntermediatePasses;
    glBindFramebuffer(GL_FRAMEBUFFER, last ? targetFbo : mTargetSets[mActiveSlot].mixTarget.fbo);
    glViewport(0, 0, static_cast<GLsizei>(outW), static_cast<GLsizei>(outH));
    glDisable(GL_SCISSOR_TEST);

    mLastRegionCount = 0;
    if (mDirectQuarterCapture) {
        glDisable(GL_BLEND);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        mFastCompositeProgram.useProgram();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, mTargetSets[mActiveSlot].quarterTargetB.texture);
        glUniform1i(mFastBlurTexLoc, 0);
        const float radiusNorm = std::clamp(static_cast<float>(layer.backgroundBlurRadius) / 48.0f,
                                            0.0f, 1.0f);
        const bool useGlassOptics = mConfig.refractionEnabled && mActiveQuality >= 1;
        glUniform1f(mFastSatLoc, useGlassOptics ? (1.0f + kGlassChromaBoost * radiusNorm) : 1.0f);
        drawFullscreenQuad(mFastPosLoc, mFastUvLoc);

    } else if (mTargetSets[mActiveSlot].mixTarget.texture == 0) {
        return INVALID_OPERATION;
    }

    auto transformRect = [&](const FloatRect& local) -> FloatRect {
        const mat4 m = display.globalTransform * layer.geometry.positionTransform;
        const vec4 p0 = m * vec4(local.left, local.top, 0.0f, 1.0f);
        const vec4 p1 = m * vec4(local.right, local.bottom, 0.0f, 1.0f);
        return FloatRect(std::min(p0.x, p1.x), std::min(p0.y, p1.y),
                         std::max(p0.x, p1.x), std::max(p0.y, p1.y));
    };

    // Corner radii are given in layer pixels. A mirrored or recorded display draws the layer
    // at another size, so the corners have to follow the same scale as the rectangle.
    const mat4 toDisplay = display.globalTransform * layer.geometry.positionTransform;
    const float radiusScale = std::sqrt(std::abs(
            toDisplay[0][0] * toDisplay[1][1] - toDisplay[1][0] * toDisplay[0][1]));

    const float layerAlpha = std::clamp(static_cast<float>(layer.alpha), 0.0f, 1.0f);
    const bool hasFullBlur = layer.backgroundBlurRadius > 0;
    const bool hasRegions = !layer.blurRegions.empty();

    if (!mDirectQuarterCapture && hasFullBlur) {
        if (last) {
            glDisable(GL_BLEND);
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            glClear(GL_COLOR_BUFFER_BIT);
        } else {
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        }
        const FloatRect boundsPx = transformRect(layer.geometry.boundaries);
        const float r = std::max(0.0f, layer.geometry.roundedCornersRadius) * radiusScale;
        const float radii[4] = {r, r, r, r};
        const float radiusNorm = std::clamp(static_cast<float>(layer.backgroundBlurRadius) / 48.0f,
                                            0.0f, 1.0f);
        if (!last) glEnable(GL_SCISSOR_TEST);
        compositeSingleRect(boundsPx, radii, layerAlpha, radiusNorm, last, nullptr);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
    } else if (last && !hasFullBlur) {
        FloatRect covered(0, 0, 0, 0);
        for (const auto& region : layer.blurRegions) {
            if (region.blurRadius == 0 || region.alpha * layerAlpha < 0.996f) continue;
            const FloatRect px = transformRect(FloatRect(float(region.left), float(region.top),
                                                         float(region.right), float(region.bottom)));
            const float radii[4] = {region.cornerRadiusTL * radiusScale,
                                    region.cornerRadiusTR * radiusScale,
                                    region.cornerRadiusBR * radiusScale,
                                    region.cornerRadiusBL * radiusScale};
            const FloatRect in = flatInterior(px, radii);
            if ((in.right - in.left) * (in.bottom - in.top) >
                (covered.right - covered.left) * (covered.bottom - covered.top)) {
                covered = in;
            }
        }
        blitBackdropTo(targetFbo, outW, outH, &covered);
    }

    if (hasRegions) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_SCISSOR_TEST);
        for (const auto& region : layer.blurRegions) {
            if (region.blurRadius == 0 || region.alpha <= 0.0f) {
                continue;
            }
            const FloatRect localRect(static_cast<float>(region.left),
                                      static_cast<float>(region.top),
                                      static_cast<float>(region.right),
                                      static_cast<float>(region.bottom));
            const FloatRect regionPx = transformRect(localRect);
            if (!(regionPx.right > regionPx.left && regionPx.bottom > regionPx.top)) continue;
            ++mLastRegionCount;
            const float radii[4] = {
                region.cornerRadiusTL * radiusScale,
                region.cornerRadiusTR * radiusScale,
                region.cornerRadiusBR * radiusScale,
                region.cornerRadiusBL * radiusScale,
            };
            const float radiusNorm = std::clamp(static_cast<float>(region.blurRadius) / 48.0f,
                                                0.0f, 1.0f);
            compositeRegion(regionPx, radii, region.alpha * layerAlpha, radiusNorm);
        }
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
        if (mLastRegionCount > 0) ++mRegionFrameCount;
    }

    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glEnableVertexAttribArray(0);
    return NO_ERROR;
}

void BlurFilter::dump(std::string& result) const {
    StringAppendF(&result, "RenderEngine BlurFilter (A17 KawaseDualV2 backport):\n");
    StringAppendF(&result, "  initialized=%d runtimeEnabled=%d quality=%d(active=%d) refraction=%d\n",
                  mInitialized ? 1 : 0, mConfig.enabled ? 1 : 0,
                  mConfig.quality, mActiveQuality, mConfig.refractionEnabled ? 1 : 0);
    StringAppendF(&result, "  regionFrames=%" PRIu64 " lastBlurRegions=%zu radius=%u direct=%d intermediate=%" PRIu64 "\n",
                  mRegionFrameCount, mLastRegionCount, mEffectiveRadius, mDirectQuarterCapture, mIntermediatePasses);
    StringAppendF(&result, "  targets=%ux%u(q=%ux%u,e=%ux%u) reallocs=%" PRIu64 " blurFrames=%" PRIu64
                           " degradedFrames=%" PRIu64 " avgBlurTimeMs=%.2f\n",
                  mTargetSets[mActiveSlot].displayWidth, mTargetSets[mActiveSlot].displayHeight,
                  mTargetSets[mActiveSlot].quarterTargetA.width, mTargetSets[mActiveSlot].quarterTargetA.height,
                  mTargetSets[mActiveSlot].eighthTarget.width, mTargetSets[mActiveSlot].eighthTarget.height,
                  mTargetReallocCount, mBlurFrameCount, mDegradedFrameCount, mAvgBlurTimeMs);
}

} // namespace gl
} // namespace renderengine
} // namespace android
