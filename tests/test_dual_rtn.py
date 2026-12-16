"""Unit tests verifying fixed-scale MXFP4 & FP8 projection survival and scale invariance."""
import torch
from dual_rtn import dual_rtn_delta_fp8_, dual_rtn_fp4_, dual_rtn_fp8_, pack_fp4_codes
from dual_rtn.solver import _fp4_tables


def test_mxfp4_dual_rtn_beats_plain_rtn_and_preserves_scales():
    H, I, rank = 2048, 512, 4
    g = torch.Generator(device="cpu").manual_seed(7)
    w_float = torch.randn((H, I), generator=g) * 0.04
    blocks = w_float.view(H, I // 32, 32)
    exp2 = torch.ceil(torch.log2(blocks.abs().amax(dim=-1).clamp_min(1e-8) / 6.0))
    scale = torch.pow(2.0, exp2)
    scale_orig = scale.clone()

    _, _, mids, codes = _fp4_tables(torch.device("cpu"))
    xn = (w_float / scale.repeat_interleave(32, dim=1)).clamp_(-6.0, 6.0)
    w_packed = pack_fp4_codes(torch.bucketize(xn, mids), codes, torch.uint8)

    Q, _ = torch.linalg.qr(torch.randn((H, rank), generator=g), mode="reduced")
    B = Q.T.contiguous()

    res_plain = dual_rtn_fp4_(w_packed.clone(), scale, B, strength=1.0, iters=1, norm_preserve=True)
    res_dual = dual_rtn_fp4_(w_packed.clone(), scale, B, strength=1.0, iters=32, norm_preserve=True)

    assert torch.equal(scale, scale_orig), "ue8m0 block scales must remain untouched"
    assert res_dual["undone"] < 0.02, f"Expected <2% undone, got {res_dual['undone']:.4f}"
    assert res_plain["undone"] > 0.70, f"Expected plain RTN to lose >70%, got {res_plain['undone']:.4f}"


def test_fp8_dual_rtn_and_low_rank_delta_fold_in():
    if not hasattr(torch, "float8_e4m3fn"):
        return
    H, I, rank = 512, 256, 4
    g = torch.Generator(device="cpu").manual_seed(11)
    w_float = torch.randn((H, I), generator=g) * 0.05
    blocks = w_float.view(H // 32, 32, I // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    scale_orig = scale.clone()

    s_exp = scale.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    w_fp8 = (w_float / s_exp).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)

    Q, _ = torch.linalg.qr(torch.randn((H, rank), generator=g), mode="reduced")
    B = Q.T.contiguous()
    res_fp8 = dual_rtn_fp8_(w_fp8.clone(), scale, B, strength=1.0, iters=24, norm_preserve=True)
    assert torch.equal(scale, scale_orig)
    assert res_fp8["undone"] < 0.01, f"Expected <1% FP8 undone, got {res_fp8['undone']:.4f}"

    U = torch.randn((H, 8), generator=g) * 0.01
    V = torch.randn((8, I), generator=g) * 0.01
    undone_delta = dual_rtn_delta_fp8_(w_fp8.clone(), scale, U, V, alpha=1.0, iters=16)
    assert undone_delta < 0.05, f"Expected <5% delta fold-in undone, got {undone_delta:.4f}"


if __name__ == "__main__":
    test_mxfp4_dual_rtn_beats_plain_rtn_and_preserves_scales()
    test_fp8_dual_rtn_and_low_rank_delta_fold_in()
    print("ALL_DUAL_RTN_TESTS_PASSED")
