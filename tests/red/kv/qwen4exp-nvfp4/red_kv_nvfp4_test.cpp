// tests/red/kv/qwen4exp-nvfp4/red_kv_nvfp4_test.cpp - the red test of the row kv:Qwen4-35B-A3B/nvfp4.
//
// WHAT IT CHECKS, THE SUBJECT, THE BYTES OF THE FORM, THE FAKES AND THE CONTROL.  These are the helper's
// (tests/red/support/red_kv_forms.hpp): the model's own --kv list holds the nvfp4 form, so a start on this backend
// must run the cache in that form, in the bytes the form needs, with logits that are the fp16 ones up to a bound but
// not the same numbers. The form is the parameter this entry gives the helper.
#include "red_kv_forms.hpp"

int main(int argc, char** argv) {
    return redsupport::kv_main(redsupport::kv_nvfp4(), argc, argv);
}
