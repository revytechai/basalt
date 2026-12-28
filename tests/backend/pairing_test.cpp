// tests/backend/pairing_test.cpp - which device of one backend is the same card as a device of another, over fixtures of devices.
//
// Matching is by what names the hardware (the device UUID, then the PCI address, then the LUID), never by ordinal: the two APIs
// number the same cards differently. The swapped-order fixtures are the falsifier: a pairing by ordinal gets them wrong.
#include "basalt/backend/pairing.hpp"
#include "basalt/backend/policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// fixture identities: made up for the test, not any real card's
static const char* kUuidA = "11111111111111111111111111111111";
static const char* kUuidB = "22222222222222222222222222222222";
static const char* kUuidIntel = "33333333333333333333333333333333";
static const char* kPciA = "0000:03:00.0";
static const char* kPciB = "0000:0a:00.0";
static const char* kPciIntel = "0000:00:02.0";

static DeviceDesc card(uint32_t vendor_id, const char* name, const char* uuid, const char* pci, const char* luid = "") {
    DeviceDesc d;
    d.vendor_id = vendor_id;
    d.vendor = vendor_of_id(vendor_id);
    d.name = name;
    d.uuid = uuid;
    d.bus_id = pci;
    d.luid = luid;
    return d;
}

// two NVIDIA cards, the two APIs in opposite orders: pairing crosses over
static void pairing_crosses_over() {
    const std::vector<DeviceDesc> cuda = {card(kVendorIdNvidia, "card A", kUuidA, kPciA), card(kVendorIdNvidia, "card B", kUuidB, kPciB)};
    const std::vector<DeviceDesc> vulkan = {card(kVendorIdNvidia, "card B", kUuidB, kPciB), card(kVendorIdNvidia, "card A", kUuidA, kPciA)};
    const Pairing p = pair_devices(cuda, vulkan);
    CHECK(p.b_of_a.size() == 2 && p.b_of_a[0] == 1 && p.b_of_a[1] == 0);   // by ordinal it would be 0 and 1
    CHECK(p.by[0] == PairKey::Uuid && p.by[1] == PairKey::Uuid);
    const Pairing back = pair_devices(vulkan, cuda);
    CHECK(back.b_of_a[0] == 1 && back.b_of_a[1] == 0);
}

// one side has no UUID (an adapter that does not read it yet): the PCI address pairs them, in either case of letters
static void pairing_by_pci_address() {
    const std::vector<DeviceDesc> cuda = {card(kVendorIdNvidia, "card A", "", "0000:03:00.0"), card(kVendorIdNvidia, "card B", "", "0000:0A:00.0")};
    const std::vector<DeviceDesc> vulkan = {card(kVendorIdNvidia, "card B", kUuidB, kPciB), card(kVendorIdNvidia, "card A", kUuidA, kPciA)};
    const Pairing p = pair_devices(cuda, vulkan);
    CHECK(p.b_of_a[0] == 1 && p.b_of_a[1] == 0);
    CHECK(p.by[0] == PairKey::Pci && p.by[1] == PairKey::Pci);
}

// an Intel iGPU and an NVIDIA dGPU: CUDA sees only the NVIDIA one
static void pairing_leaves_the_igpu_alone() {
    const std::vector<DeviceDesc> vulkan = {card(kVendorIdIntel, "iGPU", kUuidIntel, kPciIntel), card(kVendorIdNvidia, "dGPU", kUuidA, kPciA)};
    const std::vector<DeviceDesc> cuda = {card(kVendorIdNvidia, "dGPU", kUuidA, kPciA)};
    const Pairing p = pair_devices(cuda, vulkan);
    CHECK(p.b_of_a.size() == 1 && p.b_of_a[0] == 1);   // the NVIDIA one, not ordinal 0
    const Pairing q = pair_devices(vulkan, cuda);
    CHECK(q.b_of_a[0] == -1 && q.by[0] == PairKey::None);   // the iGPU has no CUDA twin
    CHECK(q.b_of_a[1] == 0 && q.by[1] == PairKey::Uuid);
}

// no UUID, no PCI address, no LUID: never paired, never guessed
static void pairing_without_an_identity() {
    const std::vector<DeviceDesc> a = {card(kVendorIdNvidia, "x", "", "")}, b = {card(kVendorIdNvidia, "x", "", "")};
    const Pairing p = pair_devices(a, b);
    CHECK(p.b_of_a[0] == -1 && p.by[0] == PairKey::None);
    const std::vector<DeviceDesc> c = {card(kVendorIdNvidia, "x", kUuidA, kPciA)};
    CHECK(pair_devices(a, c).b_of_a[0] == -1 && pair_devices(c, a).b_of_a[0] == -1);
}

// two UUIDs that differ are two cards, even at the same PCI address (a stale or wrong address does not override)
static void pairing_of_two_uuids() {
    const std::vector<DeviceDesc> a = {card(kVendorIdNvidia, "x", kUuidA, kPciA)}, b = {card(kVendorIdNvidia, "y", kUuidB, kPciA)};
    CHECK(pair_devices(a, b).b_of_a[0] == -1);
}

// a LUID pairs when nothing else is known
static void pairing_by_luid() {
    const std::vector<DeviceDesc> a = {card(kVendorIdAmd, "x", "", "", "00000000000000ab")};
    const std::vector<DeviceDesc> b = {card(kVendorIdIntel, "z", "", "", "0000000000000001"), card(kVendorIdAmd, "y", "", "", "00000000000000AB")};
    const Pairing p = pair_devices(a, b);
    CHECK(p.b_of_a[0] == 1 && p.by[0] == PairKey::Luid);
}

// a device of b is paired once
static void pairing_pairs_a_device_once() {
    const std::vector<DeviceDesc> a = {card(kVendorIdNvidia, "x", kUuidA, ""), card(kVendorIdNvidia, "x again", kUuidA, "")};
    const std::vector<DeviceDesc> b = {card(kVendorIdNvidia, "x", kUuidA, "")};
    const Pairing p = pair_devices(a, b);
    CHECK(p.b_of_a[0] == 0 && p.b_of_a[1] == -1);
}

// the identity written as hex, and the kinds and the keys named
static void identities_and_names() {
    const unsigned char u[4] = {0x0a, 0xff, 0x00, 0x7c};
    CHECK(identity_hex(u, 4) == "0aff007c" && identity_hex(u, 0).empty());
    CHECK(std::string(device_kind_name(DeviceKind::Discrete)) == "discrete" && std::string(device_kind_name(DeviceKind::Integrated)) == "integrated");
    CHECK(std::string(device_kind_name(DeviceKind::Cpu)) == "cpu" && std::string(device_kind_name(DeviceKind::Virtual)) == "virtual" &&
          std::string(device_kind_name(DeviceKind::Unknown)) == "unknown");
    CHECK(std::string(pair_key_name(PairKey::Uuid)) == "device uuid" && std::string(pair_key_name(PairKey::None)) == "unpaired");
}

int main() {
    pairing_crosses_over();
    pairing_by_pci_address();
    pairing_leaves_the_igpu_alone();
    pairing_without_an_identity();
    pairing_of_two_uuids();
    pairing_by_luid();
    pairing_pairs_a_device_once();
    identities_and_names();
    if (g_fail == 0) std::printf("pairing_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
