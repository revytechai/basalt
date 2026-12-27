#include "matvec_q8_0.spv.h"
#include "matvec_q8_0_shared.spv.h"
#include "quantize_act.spv.h"
#if BASALT_VK_HAVE_INT_DOT_SHADER
#include "matvec_q8_0_dot.spv.h"
#include "matvec_q8_0_dot_shared.spv.h"
#endif
