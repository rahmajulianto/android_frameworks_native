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

#include "GenericProgram.h"

#include <log/log.h>
#include <vector>

namespace android {
namespace renderengine {
namespace gl {

GenericProgram::~GenericProgram() {
    reset();
}

void GenericProgram::reset() {
    if (mProgram != 0) {
        glDeleteProgram(mProgram);
        mProgram = 0;
    }
    if (mVertexShader != 0) {
        glDeleteShader(mVertexShader);
        mVertexShader = 0;
    }
    if (mFragmentShader != 0) {
        glDeleteShader(mFragmentShader);
        mFragmentShader = 0;
    }
    mInitialized = false;
}

bool GenericProgram::compile(const std::string& vertexShader, const std::string& fragmentShader) {
    reset();
    mVertexShader = buildShader(vertexShader.c_str(), GL_VERTEX_SHADER);
    if (mVertexShader == 0) {
        reset();
        return false;
    }
    mFragmentShader = buildShader(fragmentShader.c_str(), GL_FRAGMENT_SHADER);
    if (mFragmentShader == 0) {
        reset();
        return false;
    }
    mProgram = glCreateProgram();
    if (mProgram == 0) {
        ALOGE("GenericProgram: glCreateProgram failed");
        reset();
        return false;
    }
    glAttachShader(mProgram, mVertexShader);
    glAttachShader(mProgram, mFragmentShader);
    glLinkProgram(mProgram);

    GLint status = GL_FALSE;
    glGetProgramiv(mProgram, GL_LINK_STATUS, &status);
    if (status != GL_TRUE) {
        GLint logLen = 0;
        glGetProgramiv(mProgram, GL_INFO_LOG_LENGTH, &logLen);
        if (logLen > 0) {
            std::vector<char> infoLog(static_cast<size_t>(logLen) + 1, 0);
            glGetProgramInfoLog(mProgram, logLen, nullptr, infoLog.data());
            ALOGE("GenericProgram link error: %s", infoLog.data());
        } else {
            ALOGE("GenericProgram link error (no log)");
        }
        reset();
        return false;
    }

    mInitialized = true;
    return true;
}

GLuint GenericProgram::buildShader(const char* source, GLenum type) {
    GLuint shader = glCreateShader(type);
    if (shader == 0) {
        ALOGE("GenericProgram: glCreateShader(%u) failed", type);
        return 0;
    }
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint status = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status != GL_TRUE) {
        GLint logLen = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLen);
        if (logLen > 0) {
            std::vector<char> infoLog(static_cast<size_t>(logLen) + 1, 0);
            glGetShaderInfoLog(shader, logLen, nullptr, infoLog.data());
            ALOGE("GenericProgram shader compile error (%s): %s",
                  type == GL_VERTEX_SHADER ? "VS" : "FS", infoLog.data());
        }
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

GLint GenericProgram::getAttributeLocation(const char* name) const {
    return mProgram != 0 ? glGetAttribLocation(mProgram, name) : -1;
}

GLint GenericProgram::getUniformLocation(const char* name) const {
    return mProgram != 0 ? glGetUniformLocation(mProgram, name) : -1;
}

void GenericProgram::useProgram() const {
    if (mProgram != 0) {
        glUseProgram(mProgram);
    }
}

} // namespace gl
} // namespace renderengine
} // namespace android
