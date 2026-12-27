// src/moe/pack_identity_test.cpp - the source-pack identity: SHA-256 against the FIPS 180-4 vectors, and an
// identity that changes with any section digest, the pack size, the block size or the warm format, and never with
// the order the sections are listed in.  Any MoE model's warm copy and snapshot carry this identity.
#include "moe/pack_identity.hpp"
#include "moe/pack_identity_file.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace moe = basalt::moe;
int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

std::string hex_of(const std::string& s) {
    return moe::identity_hex(moe::sha256(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

void test_sha256() {
    expect(hex_of("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of nothing");
    expect(hex_of("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of abc");
    expect(hex_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
           "sha256 of the two-block vector");
    moe::Sha256 h;   // a million 'a', fed in uneven pieces
    const std::string piece(997, 'a');
    size_t left = 1000000;
    while (left) {
        const size_t n = left < piece.size() ? left : piece.size();
        h.update(reinterpret_cast<const uint8_t*>(piece.data()), n);
        left -= n;
    }
    expect(moe::identity_hex(h.finish()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
           "sha256 of a million a, streamed");
}

moe::SectionDigest sec(const std::string& name, uint8_t fill) {
    moe::SectionDigest s;
    s.name = name;
    s.sha256.fill(fill);
    return s;
}

const std::vector<moe::SectionDigest> kSections = {sec("meta", 1), sec("experts", 2), sec("gguf", 3)};

moe::PackIdentity id_of(const std::vector<moe::SectionDigest>& s, uint64_t bytes = 1000, uint64_t block = 4096,
                        const char* fmt = "q2a-g32-fp8") {
    moe::PackIdentity id{};
    std::string err;
    expect(moe::pack_identity(s, bytes, block, fmt, id, err), "an identity is built: " + err);
    return id;
}

/// The byte layout pinned by a known answer, computed outside basalt (Python hashlib over the layout basalt(5)
/// documents): any change to it would orphan every warm copy and snapshot, so it must be a deliberate one.
void test_known_answer() {
    expect(moe::identity_hex(id_of(kSections)) == "85203d8784a45f39d9ce11ce8ad5cea00ae247ef8b79ba61ba970ed12348d87a",
           "the identity of a fixed section list is the known answer");
}

void test_identity() {
    const moe::PackIdentity base = id_of(kSections);
    expect(!moe::is_unset(base), "an identity is never all zero");
    std::vector<moe::SectionDigest> shuffled = {kSections[2], kSections[0], kSections[1]};
    expect(id_of(shuffled) == base, "the section order does not matter (sorted by name)");
    std::vector<moe::SectionDigest> changed = kSections;
    changed[1].sha256[31] ^= 1;   // the same layout, other weights: the experts digest differs
    expect(id_of(changed) != base, "a changed section digest (other weights, same layout) changes the identity");
    expect(id_of(kSections, 1001) != base, "a changed pack size changes the identity");
    expect(id_of(kSections, 1000, 8192) != base, "a changed block size changes the identity");
    expect(id_of(kSections, 1000, 4096, "q3a-g32-fp8") != base, "a changed warm format changes the identity");
    std::vector<moe::SectionDigest> renamed = kSections;
    renamed[0].name = "meta2";
    expect(id_of(renamed) != base, "a renamed section changes the identity");
    std::vector<moe::SectionDigest> split = {sec("ab", 1), sec("c", 2)}, joined = {sec("a", 1), sec("bc", 2)};
    expect(id_of(split) != id_of(joined), "names cannot run together (each name is length-prefixed)");
    moe::PackIdentity out{};
    std::string err;
    std::vector<moe::SectionDigest> unrecorded = kSections;
    unrecorded[2].sha256.fill(0);
    expect(!moe::pack_identity(unrecorded, 1000, 4096, "none", out, err) && err.find("gguf") != std::string::npos &&
               moe::is_unset(out),
           "a section with no recorded digest gives no identity, naming it (err '" + err + "')");
    expect(!moe::pack_identity({}, 1000, 4096, "none", out, err) && moe::is_unset(out), "a pack with no sections gives no identity");
    std::vector<moe::SectionDigest> twice = {sec("meta", 1), sec("meta", 1)};
    expect(!moe::pack_identity(twice, 1000, 4096, "none", out, err) && err.find("twice") != std::string::npos,
           "a section named twice gives no identity (err '" + err + "')");
}

// The experts' own identity: their two sections and nothing else of the pack.
void test_experts() {
    using Section = basalt::core::ModelFile::Section;
    const auto section = [](const char* name, uint8_t fill, uint64_t bytes) {
        Section s;
        s.name = name;
        s.bytes = bytes;
        s.sha256.fill(fill);
        return s;
    };
    const std::vector<Section> pack = {section("meta", 1, 10), section("experts", 2, 1000), section("experts.layout", 3, 50)};
    std::string err;
    const auto id = [&](std::vector<Section> s) {
        moe::PackIdentity out{};
        return moe::expert_identity(s, out, err) ? out : moe::PackIdentity{};
    };
    const moe::PackIdentity base = id(pack);
    expect(!moe::is_unset(base), "a pack with experts has their identity");
    auto other = pack;
    other[0].sha256.fill(9);
    other[0].bytes = 11;
    expect(id(other) == base, "another section does not change it");
    for (const size_t i : {(size_t) 1, (size_t) 2}) {
        other = pack;
        other[i].sha256[31] ^= 1;
        expect(id(other) != base, "one bit of a digest of '" + other[i].name + "' changes it");
        other = pack;
        other[i].sha256.fill(0);
        expect(moe::is_unset(id(other)) && err.find(other[i].name) != std::string::npos, "without the digest there is none (err '" + err + "')");
        other = pack;
        other.erase(other.begin() + (std::ptrdiff_t) i);
        expect(moe::is_unset(id(other)) && err.find("no section") != std::string::npos, "without the section there is none (err '" + err + "')");
    }
}

}  // namespace

int main() {
    test_experts();
    test_known_answer();
    test_sha256();
    test_identity();
    if (g_fail) {
        std::printf("moe_pack_identity_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("moe_pack_identity_test: all ok\n");
    return 0;
}
