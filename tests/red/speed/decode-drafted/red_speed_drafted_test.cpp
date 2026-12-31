// tests/red/speed/decode-drafted/red_speed_drafted_test.cpp - the red test of the row speed:decode-drafted.
//
// WHAT IT CHECKS.  The decode of 32 tokens with the drafter at work must be at least as fast as the CUDA run of the
// same day on the same host. The drafter is asked for by a flag here: a run without one says nothing about the default.
//
// THE MEASUREMENT.  Each engine says how long the decode took: in the line that closes the run, "prompt P ms, N tokens
// in T ms" (src/program/generate/adapter.cpp), or in its table of figures, "decode   N tokens in T ms". The
// check reads that line out of the run's output. Timing the whole process would not do: the start's own seconds are in
// that time and hide the decode. The number of tokens must be the tokens the row names.
//
// THE DRAFTING.  The run must have drafted: the line that closes a drafting run says how many drafts it offered
// ("windows N of T tokens: A of O drafts accepted"). A run that took the setting and offered no draft did not do what
// the row asks, and its decode is the plain one: the check fails on it, and it fails with the code of the row.
//
// THE RUNS.  Three runs of each engine, in turn: the Vulkan engine, the CUDA engine, the Vulkan engine, the CUDA
// engine, the Vulkan engine, the CUDA engine. The comparison takes the median of the three of each, so one slow run
// of one engine does not decide the row.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls: the output of the
// runs of the two engines. The program as it is runs the two engines over the same pack and the same prompt, with the
// drafter asked for; it needs a GPU and a real pack, and without them it says so and exits 77: it does not run against
// the real program, and the runner never counts it as red.
//
// THE FAKES.  Captured lines of the engine's own shape: the right one says the Vulkan run decoded faster, the wrong
// one slower, and the lazy one offered no draft at all.
//
// THE CONTROL.  The CUDA run held against itself: the program as it is captures its runs in the folder the runner made
// for this run, and the control reads the CUDA captures as both. It passes where the two medians are equal, which
// shows that the check reaches its end on what a real run left.
#include "red_speed.hpp"

int main(int argc, char** argv) {
    constexpr redsupport::Speed kRow = {"the decode of 32 tokens with the drafter", redsupport::SpeedLine::Decode,
                                         16, 32, "--spec 4", true, ""};
    return redsupport::speed_main(kRow, argc, argv);
}
