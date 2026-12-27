// tests/backend/selector_test.cpp - picking one device by an ordinal, a UUID prefix or a PCI address, and through the chooser: the word
// is resolved on the first backend that lists a device and the others follow the pairing. An ambiguous or unknown word is refused with the
// candidates listed.
#include "basalt/backend/builder.hpp"
#include "plain_test.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/backend/selector.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;



static DeviceDesc card(int index, const char* name, const char* uuid, const char* pci) { return plain_card(index, name, uuid, pci); }

// an ordinal
static void selection_by_ordinal(const std::vector<DeviceDesc>& devs) {
    DeviceSelection s = select_device("1", devs);
    CHECK(s.ok && s.index == 1);
    s = select_device("7", devs);
    CHECK_MSG(!s.ok && has(s.error, "device 7 not found"), "%s", s.error.c_str());
}

// a UUID prefix, in either case
static void selection_by_uuid_prefix(const std::vector<DeviceDesc>& devs) {
    DeviceSelection s = select_device("ffee", devs);
    CHECK(s.ok && s.index == 2);
    s = select_device("ABC123999", devs);
    CHECK(s.ok && s.index == 1);
}

// a prefix that matches two cards is refused, and the two are listed
static void selection_refuses_an_ambiguous_prefix(const std::vector<DeviceDesc>& devs) {
    const DeviceSelection s = select_device("abc123", devs);
    CHECK(!s.ok);
    CHECK_MSG(has(s.error, "matches 2 devices") && has(s.error, "0: card A") && has(s.error, "1: card B") && !has(s.error, "card C"), "%s", s.error.c_str());
}

// a PCI address, with and without the domain; without it two domains can match: refused
static void selection_by_pci_address(const std::vector<DeviceDesc>& devs) {
    DeviceSelection s = select_device("0000:0A:00.0", devs);
    CHECK(s.ok && s.index == 1);
    s = select_device("0a:00.0", devs);
    CHECK(s.ok && s.index == 1);
    s = select_device("03:00.0", devs);
    CHECK(!s.ok && has(s.error, "matches 2 devices") && has(s.error, "0: card A") && has(s.error, "2: card C"));
    s = select_device("0001:03:00.0", devs);
    CHECK(s.ok && s.index == 2);
}

// nothing matches, or the word is none of the three: the devices are listed
static void selection_refuses_an_unknown_word(const std::vector<DeviceDesc>& devs) {
    DeviceSelection s = select_device("deadbeef", devs);
    CHECK(!s.ok && has(s.error, "no device matches") && has(s.error, "0: card A") && has(s.error, "2: card C"));
    s = select_device("not-a-device", devs);
    CHECK(!s.ok && has(s.error, "an ordinal, a uuid prefix or a pci address"));
    s = select_device("abc", devs);   // fewer than four hex digits is not a prefix
    CHECK(!s.ok);
    s = select_device("1", {});
    CHECK(!s.ok && has(s.error, "no devices"));
}

// through the chooser: the CUDA list and the Vulkan list are in opposite orders; the word names a card, both backends land on it
static void selection_through_the_chooser() {
    const std::vector<DeviceDesc> cuda = {card(0, "card A", "abc12300000000000000000000000001", "0000:03:00.0"), card(1, "card B", "abc12399999999999999999999999992", "0000:0a:00.0")};
    const std::vector<DeviceDesc> vulkan = {cuda[1], cuda[0]};
    const_cast<DeviceDesc&>(vulkan[0]).index = 0;
    const_cast<DeviceDesc&>(vulkan[1]).index = 1;
    auto report = [](const char* name, std::vector<DeviceDesc> d, std::vector<std::string> missing) {
        ProbeReport r;
        r.name = name;
        r.state = ProbeState::Available;
        r.devices = std::move(d);
        r.ops.total = 17;
        r.ops.implemented = 17 - (int) missing.size();
        r.ops.missing = std::move(missing);
        return r;
    };
    const std::vector<ProbeReport> reports = {report("cuda", cuda, {}), report("vulkan", vulkan, {})};
    BackendRequest r;
    r.device_selector = "abc123999";
    BackendChoice c = choose_backend(r, reports, default_policy());
    CHECK_MSG(c.name == "cuda" && c.device.name == "card B" && c.device.index == 1, "%s %s", c.name.c_str(), c.device.name.c_str());
    r.want = "vulkan";
    c = choose_backend(r, reports, default_policy());
    CHECK_MSG(c.name == "vulkan" && c.device.name == "card B" && c.device.index == 0, "%s %s index %d", c.name.c_str(), c.device.name.c_str(), c.device.index);
    r.want = "auto";
    r.device_selector = "abc123";   // ambiguous: a refusal, no choice
    c = choose_backend(r, reports, default_policy());
    CHECK(c.name.empty() && has(c.error, "matches 2 devices"));
    r.device_selector = "0a:00.0";
    r.workload.model = "needs-attention";
    r.workload.ops = {"attention"};
    std::vector<ProbeReport> lacking = reports;
    --lacking[0].ops.implemented;
    lacking[0].ops.missing = {"attention"};   // cuda lacks it: the fallback lands on the same card by its identity
    c = choose_backend(r, lacking, default_policy());
    CHECK_MSG(c.name == "vulkan" && c.device.name == "card B" && c.device.index == 0, "%s %s index %d", c.name.c_str(), c.device.name.c_str(), c.device.index);
}

int main() {
    // made-up identities: two cards share the first six hex digits of their UUIDs, two share bus and device at different PCI domains
    const std::vector<DeviceDesc> devs = {card(0, "card A", "abc12300000000000000000000000001", "0000:03:00.0"),
                                          card(1, "card B", "abc12399999999999999999999999992", "0000:0a:00.0"),
                                          card(2, "card C", "ffee0000000000000000000000000003", "0001:03:00.0")};
    selection_by_ordinal(devs);
    selection_by_uuid_prefix(devs);
    selection_refuses_an_ambiguous_prefix(devs);
    selection_by_pci_address(devs);
    selection_refuses_an_unknown_word(devs);
    selection_through_the_chooser();
    if (g_fail == 0) std::printf("selector_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
