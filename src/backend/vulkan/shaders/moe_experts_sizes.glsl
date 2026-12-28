// moe_experts_sizes.glsl - the sizes of moe_experts_mma.comp's workgroup; GLSL and C++ (see moe_experts_tiles.glsl). vk_matrix.hpp has the same tiles for the dispatch, the test compares them.
const uint kSubgroups = 4u, kPairTiles = 2u, kRowTiles = 4u, kStep = 128u;   // kStep: values a step, 4 blocks
const uint kGroupPairs = kSubgroups * kPairTiles * N;                        // the most pairs of a group (VulkanDevice::coded_group_max)
const uint kOutRows = kRowTiles / (DOWN != 0 ? 1u : 2u) * M;                 // output rows a workgroup
