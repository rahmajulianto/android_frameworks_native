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

#pragma once

#include <GLES2/gl2.h>
#include <renderengine/DisplaySettings.h>
#include <renderengine/LayerSettings.h>
#include <stdint.h>
#include <string>
#include <vector>

#include "GenericProgram.h"

namespace android {
namespace renderengine {
namespace gl {

/**
 * Native GPU-accelerated real-time cross-window background blur filter.
 * Backports Android 17's KawaseBlurDualFilterV2 sampling topology
 * (1/4x input scale -> 1/8x 5-tap diamond downsample -> 1/4x 8-tap unit regular
 * heptagon upsample) onto Android 10's GLES RenderEngine with pooled FBOs,
 * static GPU VBO, Adreno TBDR GMEM fast-clear hints, direct 1/4x full-screen
 * backdrop capture, SDF rounded-rectangle BlurRegion masking, optional Liquid
 * Glass optics, and automatic Adreno 512 frame-budget degradation.
 */
class BlurFilter {
public:
    static constexpr uint32_t kMaxBlurRadius = 150;
    static constexpr size_t kTargetSlots = 2;

    BlurFilter();
    ~BlurFilter();

    BlurFilter(const BlurFilter&) = delete;
    BlurFilter& operator=(const BlurFilter&) = delete;

    bool isReady() const { return mInitialized; }
    bool isRuntimeEnabled();

    int findTargetSlot(uint32_t width, uint32_t height) const;
    size_t getActiveSlot() const { return mActiveSlot; }
    bool activateSlot(size_t slot, uint32_t radius, bool directQuarterCapture);

    status_t setAsDrawTarget(const DisplaySettings& display, uint32_t radius,
                             bool directQuarterCapture = false);

    uint32_t getCaptureWidth() const {
        const TargetSet& ts = mTargetSets[mActiveSlot];
        return mDirectQuarterCapture ? ts.quarterTargetA.width : ts.mixTarget.width;
    }

    uint32_t getCaptureHeight() const {
        const TargetSet& ts = mTargetSets[mActiveSlot];
        return mDirectQuarterCapture ? ts.quarterTargetA.height : ts.mixTarget.height;
    }

    bool isDirectQuarterCapture() const { return mDirectQuarterCapture; }

    status_t prepare(uint32_t radius);
    status_t render(GLuint targetFbo, const DisplaySettings& display,
                    const LayerSettings& layer, bool last);
    void blitBackdropTo(GLuint targetFbo, uint32_t width, uint32_t height,
                        const FloatRect* covered = nullptr);
    void dump(std::string& result) const;

private:
    struct RenderTarget {
        GLuint texture = 0;
        GLuint fbo = 0;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct TargetSet {
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;
        RenderTarget mixTarget;
        RenderTarget quarterTargetA;
        RenderTarget eighthTarget;
        RenderTarget quarterTargetB;
        uint64_t lastUsedSeq = 0;
    };

    struct RuntimeConfig {
        bool enabled = false;
        int quality = 1;
        int maxRadiusOverride = 0;
        bool refractionEnabled = true;
    };

    bool initShaders();
    bool ensureRenderTargets(uint32_t width, uint32_t height, bool needMixTarget);
    bool allocateTarget(RenderTarget& rt, uint32_t w, uint32_t h);
    void destroyRenderTarget(RenderTarget& rt);
    void destroyTargetSet(TargetSet& ts);
    void destroyAllRenderTargets();
    void refreshRuntimeConfigIfNeeded();
    void drawFullscreenQuad(GLint posLoc, GLint uvLoc) const;
    // Part of a glass region where the lens has no effect, empty when there is none.
    FloatRect flatInterior(const FloatRect& rectPx, const float radiiPx[4]) const;
    void drawScissored(float l, float t, float r, float b, GLint posLoc, GLint uvLoc) const;
    void compositeRegion(const FloatRect& rectPx, const float radiiPx[4], float blurAlpha,
                         float radiusNorm);
    void compositeSingleRect(const FloatRect& rectPx, const float radiiPx[4],
                             float blurAlpha, float radiusNorm,
                             bool drawSharpOutside, const FloatRect* hole);

    bool mInitialized = false;
    bool mDirectQuarterCapture = false;
    uint32_t mRequestedRadius = 0;
    uint32_t mEffectiveRadius = 0;

    GLuint mQuadVbo = 0;

    TargetSet mTargetSets[kTargetSlots];
    size_t mActiveSlot = 0;
    uint64_t mSlotSeq = 0;
    uint64_t mTargetReallocCount = 0;

    GenericProgram mDownsample4Program;
    GenericProgram mDownsample5Program;
    GenericProgram mHeptagonUpProgram;
    GenericProgram mFastCompositeProgram;
    GenericProgram mInteriorProgram;
    GenericProgram mCompositeProgram;
    GenericProgram mBlitProgram;

    GLint mDs4PosLoc = -1, mDs4UvLoc = -1, mDs4TexLoc = -1, mDs4TexelLoc = -1;
    GLint mDs5PosLoc = -1, mDs5UvLoc = -1, mDs5TexLoc = -1, mDs5TexelLoc = -1;
    GLint mHepPosLoc = -1, mHepUvLoc = -1, mHepTexLoc = -1, mHepTexelLoc = -1, mHepOffsetLoc = -1;
    GLint mInPosLoc = -1, mInUvLoc = -1, mInTexLoc = -1, mInTopLoc = -1, mInParamLoc = -1;
    GLint mFastPosLoc = -1, mFastUvLoc = -1, mFastBlurTexLoc = -1, mFastSatLoc = -1;
    GLint mCmpPosLoc = -1, mCmpUvLoc = -1, mCmpMixTexLoc = -1, mCmpBlurTexLoc = -1;
    GLint mCmpResLoc = -1, mCmpRectLoc = -1, mCmpRadiiLoc = -1;
    GLint mCmpAlphaLoc = -1, mCmpModeLoc = -1, mCmpRefractLoc = -1, mCmpSatLoc = -1, mCmpTileLoc = -1;
    GLint mBlitPosLoc = -1, mBlitUvLoc = -1, mBlitTexLoc = -1;

    RuntimeConfig mConfig;
    int64_t mLastPropCheckNs = 0;
    int mActiveQuality = 1;
    float mAvgBlurTimeMs = 0.0f;
    uint64_t mBlurFrameCount = 0;
    uint64_t mIntermediatePasses = 0;
    uint64_t mRegionFrameCount = 0;
    size_t mLastRegionCount = 0;
    uint64_t mDegradedFrameCount = 0;
};

} // namespace gl
} // namespace renderengine
} // namespace android
