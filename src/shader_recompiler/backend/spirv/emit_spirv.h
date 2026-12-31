// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <vector>
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Backend::SPIRV {

[[nodiscard]] std::vector<u32> EmitSPIRV(const Profile& profile, const RuntimeInfo& runtime_info,
                                         const IR::Program& program, Bindings& binding);

/// Emits the compute form of a vertex shader that only writes guest storage buffers.
/// The returned module is empty when the shader is outside the currently supported subset.
[[nodiscard]] std::vector<u32> EmitVertexSideEffectPrepassSPIRV(const Profile& profile,
                                                                const RuntimeInfo& runtime_info,
                                                                const IR::Program& program,
                                                                Bindings& binding);

/// Emits the vertex graphics form with guest storage-buffer stores disabled and bindings readonly.
[[nodiscard]] std::vector<u32> EmitVertexSideEffectGraphicsSPIRV(const Profile& profile,
                                                                 const RuntimeInfo& runtime_info,
                                                                 const IR::Program& program,
                                                                 Bindings& binding);

} // namespace Shader::Backend::SPIRV
