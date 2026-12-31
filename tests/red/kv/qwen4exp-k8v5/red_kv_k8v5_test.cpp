// tests/red/kv/qwen4exp-k8v5/red_kv_k8v5_test.cpp - the red test of the row kv:Qwen4-35B-A3B/k8v5.
//
// WHAT IT CHECKS, THE SUBJECT, THE BYTES OF THE FORM, THE FAKES AND THE CONTROL.  These are the helper's
// (tests/red/support/red_kv_forms.hpp): the model's own --kv list holds the k8v5 form, so a start on this backend
// must run the cache in that form, in the bytes the form needs, with logits that are the fp16 ones up to a bound but
// not the same numbers. The form is the parameter this entry gives the helper.
//
// THE FORM.  k8v5 turns both sides and holds the keys in Q8_0 (eight bits a value with an f16 scale per thirty-two
// values) and the values in Q5_1 (five bits a value with an f16 scale and an f16 least value per thirty-two values):
// fourteen and a half bits a position against fp16's thirty-two, so 0.453125 of its bytes.
#include "red_kv_forms.hpp"

int main(int argc, char** argv) {
    return redsupport::kv_main(redsupport::kv_k8v5(), argc, argv);
}
