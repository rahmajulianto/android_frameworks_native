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

const char* kCompositeFragShader = R"(
    precision mediump float;
    uniform sampler2D uMixTex;
    uniform sampler2D uBlurTex;
    uniform vec2 uResolution;
    uniform vec4 uRect;
    uniform vec4 uRadii;
    uniform float uAlpha;
    uniform float uMode;
    uniform float uRefraction;
    uniform float uSaturation;
    varying vec2 vUv;

    float sdRoundedBox(vec2 p, vec2 b, vec4 r) {
        vec2 rx = (p.x > 0.0) ? vec2(r.y, r.z) : vec2(r.x, r.w);
        float radius = (p.y > 0.0) ? rx.y : rx.x;
        vec2 q = abs(p) - b + radius;
        return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - radius;
    }

    void main() {
        vec2 fragPx = vUv * uResolution;
        vec2 center = 0.5 * (uRect.xy + uRect.zw);
        vec2 halfSize = max(vec2(0.5), 0.5 * (uRect.zw - uRect.xy));
        vec2 rel = fragPx - center;

        float maxR = min(halfSize.x, halfSize.y);
        vec4 clampedRadii = clamp(uRadii, vec4(0.0), vec4(maxR));
        float dist = sdRoundedBox(rel, halfSize, clampedRadii);
        float mask = clamp(1.0 - smoothstep(-0.75, 0.75, dist), 0.0, 1.0);
        float effAlpha = mask * uAlpha;

        if (uMode > 0.5 && effAlpha <= 0.002) {
            discard;
        }

        vec2 sampleUv = vUv;
        float rimHighlight = 0.0;
        if (uRefraction > 0.001 && mask > 0.001) {
            float edgeBand = clamp(1.0 - (-dist / 14.0), 0.0, 1.0);
            vec2 dir = normalize(rel + vec2(0.0001));
            vec2 refractOffset = dir * (edgeBand * edgeBand * uRefraction * 4.0) / uResolution;
            sampleUv = clamp(vUv - refractOffset, vec2(0.001), vec2(0.999));

            float borderLine = (1.0 - smoothstep(0.0, 1.5, abs(dist + 0.75))) * mask;
            float lightDir = clamp(dot(dir, vec2(-0.6, -0.8)) * 0.5 + 0.5, 0.0, 1.0);
            rimHighlight = borderLine * (0.06 + 0.14 * lightDir) * uRefraction;
        }

        vec4 blurred = texture2D(uBlurTex, sampleUv);
        if (uSaturation > 1.001) {
            float luma = dot(blurred.rgb, vec3(0.2126, 0.7152, 0.0722));
            blurred.rgb = clamp(mix(vec3(luma), blurred.rgb, uSaturation), 0.0, 1.0);
        }
        blurred.rgb = clamp(blurred.rgb + vec3(rimHighlight), 0.0, 1.0);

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

void BlurFilter::destroyAllRenderTargets() {
    destroyRenderTarget(mMixTarget);
    destroyRenderTarget(mQuarterTargetA);
    destroyRenderTarget(mEighthTarget);
    destroyRenderTarget(mQuarterTargetB);
    mDisplayWidth = 0;
    mDisplayHeight = 0;
}

bool BlurFilter::ensureRenderTargets(uint32_t width, uint32_t height, bool needMixTarget) {
    if (width == 0 || height == 0) {
        return false;
    }
    if (mDisplayWidth != width || mDisplayHeight != height ||
        mQuarterTargetA.fbo == 0 || mEighthTarget.fbo == 0 || mQuarterTargetB.fbo == 0) {
        destroyAllRenderTargets();

        const uint32_t quarterW = std::max<uint32_t>(1, width / 4);
        const uint32_t quarterH = std::max<uint32_t>(1, height / 4);
        const uint32_t eighthW = std::max<uint32_t>(1, width / 8);
        const uint32_t eighthH = std::max<uint32_t>(1, height / 8);

        if (!allocateTarget(mQuarterTargetA, quarterW, quarterH) ||
            !allocateTarget(mEighthTarget, eighthW, eighthH) ||
            !allocateTarget(mQuarterTargetB, quarterW, quarterH)) {
            destroyAllRenderTargets();
            return false;
        }
        mDisplayWidth = width;
        mDisplayHeight = height;
    }

    if (needMixTarget && mMixTarget.fbo == 0) {
        if (!allocateTarget(mMixTarget, width, height)) {
            destroyRenderTarget(mMixTarget);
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

    const RenderTarget& target = mDirectQuarterCapture ? mQuarterTargetA : mMixTarget;
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, static_cast<GLsizei>(target.width), static_cast<GLsizei>(target.height));
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    return NO_ERROR;
}

status_t BlurFilter::prepare() {
    ATRACE_CALL();
    if (!mInitialized || mQuarterTargetA.fbo == 0 || mEffectiveRadius == 0) {
        return NO_ERROR;
    }

    const int64_t tStart = nowNs();

    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glActiveTexture(GL_TEXTURE0);

    const float radiusF = static_cast<float>(mEffectiveRadius);
    const float stepScale = std::clamp(radiusF / 16.0f, 0.25f, 3.0f);

    if (!mDirectQuarterCapture && mMixTarget.texture != 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, mQuarterTargetA.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mQuarterTargetA.width),
                   static_cast<GLsizei>(mQuarterTargetA.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mDownsample4Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mMixTarget.texture);
        glUniform1i(mDs4TexLoc, 0);
        glUniform2f(mDs4TexelLoc,
                    (2.0f / static_cast<float>(mMixTarget.width)) * std::min(stepScale, 1.5f),
                    (2.0f / static_cast<float>(mMixTarget.height)) * std::min(stepScale, 1.5f));
        drawFullscreenQuad(mDs4PosLoc, mDs4UvLoc);
    }

    // Pass 1: 1/4x -> 1/8x (5-tap weighted diamond downsample)
    glBindFramebuffer(GL_FRAMEBUFFER, mEighthTarget.fbo);
    glViewport(0, 0, static_cast<GLsizei>(mEighthTarget.width),
               static_cast<GLsizei>(mEighthTarget.height));
    glClear(GL_COLOR_BUFFER_BIT);
    mDownsample5Program.useProgram();
    glBindTexture(GL_TEXTURE_2D, mQuarterTargetA.texture);
    glUniform1i(mDs5TexLoc, 0);
    glUniform2f(mDs5TexelLoc,
                (1.5f / static_cast<float>(mQuarterTargetA.width)) * std::min(stepScale, 2.0f),
                (1.5f / static_cast<float>(mQuarterTargetA.height)) * std::min(stepScale, 2.0f));
    drawFullscreenQuad(mDs5PosLoc, mDs5UvLoc);

    if (mActiveQuality >= 2 && mEffectiveRadius > 32) {
        glBindFramebuffer(GL_FRAMEBUFFER, mQuarterTargetB.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mQuarterTargetB.width),
                   static_cast<GLsizei>(mQuarterTargetB.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mHeptagonUpProgram.useProgram();
        glBindTexture(GL_TEXTURE_2D, mEighthTarget.texture);
        glUniform1i(mHepTexLoc, 0);
        glUniform2f(mHepTexelLoc, 1.0f / static_cast<float>(mEighthTarget.width),
                    1.0f / static_cast<float>(mEighthTarget.height));
        glUniform1f(mHepOffsetLoc, stepScale * 0.75f);
        drawFullscreenQuad(mHepPosLoc, mHepUvLoc);

        glBindFramebuffer(GL_FRAMEBUFFER, mEighthTarget.fbo);
        glViewport(0, 0, static_cast<GLsizei>(mEighthTarget.width),
                   static_cast<GLsizei>(mEighthTarget.height));
        glClear(GL_COLOR_BUFFER_BIT);
        mDownsample4Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mQuarterTargetB.texture);
        glUniform1i(mDs4TexLoc, 0);
        glUniform2f(mDs4TexelLoc,
                    (1.5f / static_cast<float>(mQuarterTargetB.width)) * stepScale,
                    (1.5f / static_cast<float>(mQuarterTargetB.height)) * stepScale);
        drawFullscreenQuad(mDs4PosLoc, mDs4UvLoc);
    }

    // Pass 2: 1/8x -> 1/4x (8-tap unit regular heptagon upsample)
    glBindFramebuffer(GL_FRAMEBUFFER, mQuarterTargetB.fbo);
    glViewport(0, 0, static_cast<GLsizei>(mQuarterTargetB.width),
               static_cast<GLsizei>(mQuarterTargetB.height));
    glClear(GL_COLOR_BUFFER_BIT);
    if (mActiveQuality == 0) {
        mDownsample5Program.useProgram();
        glBindTexture(GL_TEXTURE_2D, mEighthTarget.texture);
        glUniform1i(mDs5TexLoc, 0);
        glUniform2f(mDs5TexelLoc,
                    (1.25f / static_cast<float>(mEighthTarget.width)) * stepScale,
                    (1.25f / static_cast<float>(mEighthTarget.height)) * stepScale);
        drawFullscreenQuad(mDs5PosLoc, mDs5UvLoc);
    } else {
        mHeptagonUpProgram.useProgram();
        glBindTexture(GL_TEXTURE_2D, mEighthTarget.texture);
        glUniform1i(mHepTexLoc, 0);
        glUniform2f(mHepTexelLoc, 1.0f / static_cast<float>(mEighthTarget.width),
                    1.0f / static_cast<float>(mEighthTarget.height));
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

void BlurFilter::blitBackdropTo(GLuint targetFbo, uint32_t width, uint32_t height) {
    const GLuint srcTex = mDirectQuarterCapture ? mQuarterTargetA.texture : mMixTarget.texture;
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
    drawFullscreenQuad(mBlitPosLoc, mBlitUvLoc);
    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glEnableVertexAttribArray(0);
}

void BlurFilter::compositeSingleRect(const FloatRect& rectPx, const float radiiPx[4],
                                     float blurAlpha, float radiusNorm,
                                     bool drawSharpOutside) {
    mCompositeProgram.useProgram();

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, mMixTarget.texture);
    glUniform1i(mCmpMixTexLoc, 0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, mQuarterTargetB.texture);
    glUniform1i(mCmpBlurTexLoc, 1);

    glUniform2f(mCmpResLoc, static_cast<float>(mDisplayWidth), static_cast<float>(mDisplayHeight));
    glUniform4f(mCmpRectLoc, rectPx.left, rectPx.top, rectPx.right, rectPx.bottom);
    glUniform4f(mCmpRadiiLoc, radiiPx[0], radiiPx[1], radiiPx[2], radiiPx[3]);
    glUniform1f(mCmpAlphaLoc, std::clamp(blurAlpha, 0.0f, 1.0f));
    glUniform1f(mCmpModeLoc, drawSharpOutside ? 0.0f : 1.0f);

    const bool useGlassOptics = mConfig.refractionEnabled && mActiveQuality >= 1;
    glUniform1f(mCmpRefractLoc, useGlassOptics ? std::clamp(radiusNorm, 0.0f, 1.0f) : 0.0f);
    glUniform1f(mCmpSatLoc, useGlassOptics ? (1.0f + 0.12f * std::clamp(radiusNorm, 0.0f, 1.0f)) : 1.0f);

    drawFullscreenQuad(mCmpPosLoc, mCmpUvLoc);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0);
}

status_t BlurFilter::render(GLuint targetFbo, const DisplaySettings& display,
                            const LayerSettings& layer) {
    ATRACE_CALL();
    if (!mInitialized || mQuarterTargetB.texture == 0) {
        return INVALID_OPERATION;
    }

    const uint32_t outW = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getWidth()));
    const uint32_t outH = static_cast<uint32_t>(std::max(0, display.physicalDisplay.getHeight()));

    glBindFramebuffer(GL_FRAMEBUFFER, targetFbo);
    glViewport(0, 0, static_cast<GLsizei>(outW), static_cast<GLsizei>(outH));
    glDisable(GL_SCISSOR_TEST);

    if (mDirectQuarterCapture && layer.backgroundBlurRadius > 0 && layer.blurRegions.empty()) {
        glDisable(GL_BLEND);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        mFastCompositeProgram.useProgram();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, mQuarterTargetB.texture);
        glUniform1i(mFastBlurTexLoc, 0);
        const float radiusNorm = std::clamp(static_cast<float>(layer.backgroundBlurRadius) / 48.0f,
                                            0.0f, 1.0f);
        const bool useGlassOptics = mConfig.refractionEnabled && mActiveQuality >= 1;
        glUniform1f(mFastSatLoc, useGlassOptics ? (1.0f + 0.12f * radiusNorm) : 1.0f);
        drawFullscreenQuad(mFastPosLoc, mFastUvLoc);

        glUseProgram(0);
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glEnableVertexAttribArray(0);
        return NO_ERROR;
    }

    if (mMixTarget.texture == 0) {
        return INVALID_OPERATION;
    }

    auto transformRect = [&](const FloatRect& local) -> FloatRect {
        const mat4 m = display.globalTransform * layer.geometry.positionTransform;
        const vec4 p0 = m * vec4(local.left, local.top, 0.0f, 1.0f);
        const vec4 p1 = m * vec4(local.right, local.bottom, 0.0f, 1.0f);
        return FloatRect(std::min(p0.x, p1.x), std::min(p0.y, p1.y),
                         std::max(p0.x, p1.x), std::max(p0.y, p1.y));
    };

    const float layerAlpha = std::clamp(static_cast<float>(layer.alpha), 0.0f, 1.0f);
    const bool hasFullBlur = layer.backgroundBlurRadius > 0;
    const bool hasRegions = !layer.blurRegions.empty();

    if (hasFullBlur) {
        glDisable(GL_BLEND);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        const FloatRect boundsPx = transformRect(layer.geometry.boundaries);
        const float r = std::max(0.0f, layer.geometry.roundedCornersRadius);
        const float radii[4] = {r, r, r, r};
        const float radiusNorm = std::clamp(static_cast<float>(layer.backgroundBlurRadius) / 48.0f,
                                            0.0f, 1.0f);
        compositeSingleRect(boundsPx, radii, layerAlpha, radiusNorm, true);
    } else {
        blitBackdropTo(targetFbo, outW, outH);
    }

    if (hasRegions) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        for (const auto& region : layer.blurRegions) {
            if (region.blurRadius == 0 || region.alpha <= 0.0f) {
                continue;
            }
            const FloatRect localRect(static_cast<float>(region.left),
                                      static_cast<float>(region.top),
                                      static_cast<float>(region.right),
                                      static_cast<float>(region.bottom));
            const FloatRect regionPx = transformRect(localRect);
            const float radii[4] = {
                region.cornerRadiusTL,
                region.cornerRadiusTR,
                region.cornerRadiusBR,
                region.cornerRadiusBL,
            };
            const float radiusNorm = std::clamp(static_cast<float>(region.blurRadius) / 48.0f,
                                                0.0f, 1.0f);
            compositeSingleRect(regionPx, radii, region.alpha * layerAlpha, radiusNorm, false);
        }
        glDisable(GL_BLEND);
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
    StringAppendF(&result, "  targets=%ux%u(q=%ux%u,e=%ux%u) blurFrames=%" PRIu64
                           " degradedFrames=%" PRIu64 " avgBlurTimeMs=%.2f\n",
                  mDisplayWidth, mDisplayHeight,
                  mQuarterTargetA.width, mQuarterTargetA.height,
                  mEighthTarget.width, mEighthTarget.height,
                  mBlurFrameCount, mDegradedFrameCount, mAvgBlurTimeMs);
}

} // namespace gl
} // namespace renderengine
} // namespace android
