// tests/backend/vulkan_shader_embed_test.cpp - the shaders reach the binary: each embedded module is a whole number of
// SPIR-V words that opens with the magic number, and the reducing shaders have a module without subgroup operations.
#include "vulkan_test.hpp"

#include "vk_shaders.hpp"

using namespace vkt;

static constexpr uint32_t kSpirvMagic = 0x07230203;

int main() {
    for (int i = 0; i < (int) ShaderId::Count; ++i) {
        const ShaderId id = (ShaderId) i;
        const ShaderBlob& plain = shader_blob(id, false);
        CHECK_MSG(plain.words != nullptr && plain.word_count > 5, "shader %d has no words", i);
        CHECK_MSG(plain.words != nullptr && plain.words[0] == kSpirvMagic, "%s does not open with the SPIR-V magic", plain.name);
        CHECK_MSG(plain.bindings >= 1 && plain.push_bytes >= 4, "%s: bindings %u, push %u", plain.name, plain.bindings, plain.push_bytes);
        if (plain.reduces) {
            const ShaderBlob& only = shader_blob(id, true);
            // the shared-only module is checked before it is read: one that is not there is a failed check, not a read of nothing
            const bool there = only.words != nullptr && only.word_count > 0;
            CHECK_MSG(there, "%s has no shared-only module", plain.name);
            CHECK_MSG(only.words != plain.words, "%s's shared-only module is the plain one", plain.name);
            if (there) {
                CHECK_MSG(only.words[0] == kSpirvMagic, "%s's shared-only module does not open with the SPIR-V magic", plain.name);
                CHECK(only.word_count < plain.word_count);   // it carries no subgroup code
            }
        }
        std::printf("shader %-24s %5zu words, %u buffers, %u push bytes\n", plain.name, plain.word_count, plain.bindings, plain.push_bytes);
    }
    return finish("vulkan_shader_embed_test");
}
