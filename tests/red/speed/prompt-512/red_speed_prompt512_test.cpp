// tests/red/speed/prompt-512/red_speed_prompt512_test.cpp - the red test of the rows speed:prompt-512 and
// capability:speed-prefill.
//
// WHAT IT CHECKS.  The read of a 512-token prompt on this backend must be at least as fast as the CUDA run of the same
// day on the same host: the row is the read of that prompt, and the capability is the same read as a capability.
//
// THE MEASUREMENT.  Both engines say how many tokens of the prompt they read in how many milliseconds: "batched
// prefill N tokens in T ms" in the log of the start on a backend (src/program/generate/adapter.cpp). The check reads
// that line out of the run's output. Timing the whole process would not do: the start's own seconds are in that time
// and hide the prompt. The number of tokens must be the whole prompt but its last token, which the first window
// reads: a run that read a part of it has not read the row's prompt.
//
// THE RUNS.  Three runs of each engine, in turn: the Vulkan engine, the CUDA engine, the Vulkan engine, the CUDA
// engine, the Vulkan engine, the CUDA engine. The comparison takes the median of the three of each, so one slow run
// of one engine does not decide the row.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls: the output of the
// runs of the two engines. The program as it is runs the two engines over the same pack and the same prompt; it needs
// a GPU and a real pack, and without them it says so and exits 77: it does not run against the real program, and the
// runner never counts it as red.
//
// THE FAKES.  Captured lines of the engine's own shape: the right one says the Vulkan run read the prompt faster, the
// wrong one slower, and the lazy one read a part of the prompt only and says its short time.
//
// THE CONTROL.  The CUDA run held against itself: the program as it is captures its runs in the folder the runner made
// for this run, and the control reads the CUDA captures as both. It passes where the two medians are equal, which
// shows that the check reaches its end on what a real run left.
//
// THE PROMPT.  The program writes the prompt itself, with the ids the row names: the row names the read of a prompt of
// 512 ids, and a prompt of another size is a read of another row.
#include "red_speed.hpp"

int main(int argc, char** argv) {
    constexpr redsupport::Speed kRow = {"the read of a 512-token prompt", redsupport::SpeedLine::Prefill,
                                         512, 1, "", false, ""};
    return redsupport::speed_main(kRow, argc, argv);
}
