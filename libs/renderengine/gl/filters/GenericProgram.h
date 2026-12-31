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
#include <string>

namespace android {
namespace renderengine {
namespace gl {

class GenericProgram {
public:
    GenericProgram() = default;
    ~GenericProgram();

    GenericProgram(const GenericProgram&) = delete;
    GenericProgram& operator=(const GenericProgram&) = delete;

    bool compile(const std::string& vertexShader, const std::string& fragmentShader);
    bool isValid() const { return mInitialized && mProgram != 0; }
    GLuint getProgram() const { return mProgram; }
    GLint getAttributeLocation(const char* name) const;
    GLint getUniformLocation(const char* name) const;
    void useProgram() const;

private:
    GLuint buildShader(const char* source, GLenum type);
    void reset();

    bool mInitialized = false;
    GLuint mProgram = 0;
    GLuint mVertexShader = 0;
    GLuint mFragmentShader = 0;
};

} // namespace gl
} // namespace renderengine
} // namespace android
