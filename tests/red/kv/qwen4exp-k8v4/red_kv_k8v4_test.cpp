// tests/red/kv/qwen4exp-k8v4/red_kv_k8v4_test.cpp - the red test of the row kv:Qwen4-35B-A3B/k8v4.
//
// WHAT IT CHECKS, THE SUBJECT, THE BYTES OF THE FORM, THE FAKES AND THE CONTROL.  These are the helper's
// (tests/red/support/red_kv_forms.hpp): the model's own --kv list holds the k8v4 form, so a start on this backend
// must run the cache in that form, in the bytes the form needs, with logits that are the fp16 ones up to a bound but
// not the same numbers. The form is the parameter this entry gives the helper.
//
// THE FORM.  k8v4 keeps the keys int8 (exact attention scores) and holds the values in Q4_0 (four bits a value with an
// f16 scale per thirty-two values): 12.75 bits a position against fp16's thirty-two, so 0.3984375 of its bytes.
#include "red_kv_forms.hpp"

int main(int argc, char** argv) {
    return redsupport::kv_main(redsupport::kv_k8v4(), argc, argv);
}
