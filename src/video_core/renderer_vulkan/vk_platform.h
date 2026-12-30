// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <source_location>
#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/string_literal.h"
#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Frontend {
enum class WindowSystemType : u8;
class WindowSDL;
} // namespace Frontend

namespace Vulkan {

constexpr u32 TargetVulkanApiVersion = VK_API_VERSION_1_2;

// Vulkan 1.3 promoted these commands from KHR extensions. Keep the dispatch choice
// explicit so Vulkan 1.2 devices can use the promoted functionality through KHR.
inline void CmdBeginRendering(vk::CommandBuffer command_buffer, const vk::RenderingInfo& info,
                              u32 api_version) {
    if (api_version >= VK_API_VERSION_1_3) {
        command_buffer.beginRendering(info);
    } else {
        command_buffer.beginRenderingKHR(info);
    }
}

inline void CmdEndRendering(vk::CommandBuffer command_buffer, u32 api_version) {
    if (api_version >= VK_API_VERSION_1_3) {
        command_buffer.endRendering();
    } else {
        command_buffer.endRenderingKHR();
    }
}

inline void CmdPipelineBarrier2(vk::CommandBuffer command_buffer,
                                const vk::DependencyInfo& dependency_info, u32 api_version) {
    if (api_version >= VK_API_VERSION_1_3) {
        command_buffer.pipelineBarrier2(dependency_info);
    } else {
        command_buffer.pipelineBarrier2KHR(dependency_info);
    }
}

vk::SurfaceKHR CreateSurface(vk::Instance instance, const Frontend::WindowSDL& emu_window);

vk::UniqueInstance CreateInstance(Frontend::WindowSystemType window_type, bool enable_validation,
                                  bool enable_crash_diagnostic);

vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance instance);

template <typename T>
concept VulkanHandleType = vk::isVulkanHandleType<T>::value;

template <VulkanHandleType HandleType>
void SetObjectName(vk::Device device, const HandleType& handle, std::string_view debug_name) {
    const vk::DebugUtilsObjectNameInfoEXT name_info = {
        .objectType = HandleType::objectType,
        .objectHandle = reinterpret_cast<u64>(static_cast<typename HandleType::NativeType>(handle)),
        .pObjectName = debug_name.data(),
    };
    auto result = device.setDebugUtilsObjectNameEXT(name_info);
    if (result != vk::Result::eSuccess) {
        LOG_DEBUG(Render_Vulkan, "Could not set object debug name: {}", vk::to_string(result));
    }
}

template <VulkanHandleType HandleType, typename... Args>
void SetObjectName(vk::Device device, const HandleType& handle, const char* format,
                   const Args&... args) {
    const std::string debug_name = fmt::vformat(format, fmt::make_format_args(args...));
    SetObjectName(device, handle, debug_name);
}

template <StringLiteral msg = "">
static void Check(vk::Result r,
                  const std::source_location& location = std::source_location::current()) {
    if constexpr (msg.len <= 1) {
        ASSERT_MSG(r == vk::Result::eSuccess, "vk::Result={} at {}:{}", vk::to_string(r),
                   location.file_name(), location.line());
    } else {
        ASSERT_MSG(r == vk::Result::eSuccess, "Failed to {}: vk::Result={} at {}:{}", msg.value,
                   vk::to_string(r), location.file_name(), location.line());
    }
}

template <StringLiteral msg = "", typename T>
static T Check(vk::ResultValue<T> r,
               const std::source_location& location = std::source_location::current()) {
    if constexpr (msg.len <= 1) {
        ASSERT_MSG(r.result == vk::Result::eSuccess, "vk::Result={} at {}:{}",
                   vk::to_string(r.result), location.file_name(), location.line());
    } else {
        ASSERT_MSG(r.result == vk::Result::eSuccess, "Failed to {}: vk::Result={} at {}:{}",
                   msg.value, vk::to_string(r.result), location.file_name(), location.line());
    }
    return std::move(r.value);
}

} // namespace Vulkan
