package stablehlo

import (
	"fmt"
	"strings"

	"tensy/syntax"
)

// trySeparableConv implements automatic separable-filter contraction splitting
// (design/separable-filters.md Option B):
//
// Recognizes declarative multi-axis same-padded separable filters of the form:
//
//	sum{(ky kx)} ((y + ky - ry) in Y) * ((x + kx - rx) in X) * x[y = y + ky - ry, x = x + kx - rx] * gy * gx
//	sum{(ky kx)} (x[y = y + ky - ry, x = x + kx - rx] if ((y + ky - ry) in Y) and ((x + kx - rx) in X) else 0) * gy * gx
//
// and factors them via the distributive law into D sequential native 1D
// `stablehlo.convolution` passes (O(sum K_i) work instead of O(prod K_i)),
// recording a compiler note in `e.notes`. Respects `schedule: separable off`.
func (e *emitter) trySeparableConv(body syntax.Expr, redAxes []string, env map[string]*Val) (*Val, bool, error) {
	if len(redAxes) < 2 {
		return nil, false, nil
	}
	if e.sched != nil && !e.sched.SeparableEnabled() {
		return nil, false, nil
	}

	factors := flattenMul(body)
	if len(factors) < 3 {
		return nil, false, nil
	}

	var idxExpr *syntax.IndexExpr
	var guardExprs []syntax.Expr
	var kernelExprs []syntax.Expr

	for _, f := range factors {
		switch v := f.(type) {
		case *syntax.IfExpr:
			// `(x[...] if guard1 and guard2 else 0)`
			if ix, ok := v.ThenExpr.(*syntax.IndexExpr); ok && isZeroExpr(v.ElseExpr) && idxExpr == nil {
				idxExpr = ix
				guardExprs = append(guardExprs, flattenAnd(v.Cond)...)
				continue
			}
			return nil, false, nil
		case *syntax.IndexExpr:
			if idxExpr == nil && len(v.Items) == len(redAxes) {
				idxExpr = v
				continue
			}
			kernelExprs = append(kernelExprs, f)
		case *syntax.Binary:
			if v.Op == "and" || v.Op == "<=" || v.Op == "<" || v.Op == ">=" || v.Op == ">" {
				guardExprs = append(guardExprs, flattenAnd(v)...)
				continue
			}
			kernelExprs = append(kernelExprs, f)
		default:
			kernelExprs = append(kernelExprs, f)
		}
	}

	if idxExpr == nil || len(idxExpr.Items) != len(redAxes) || len(kernelExprs) != len(redAxes) {
		return nil, false, nil
	}

	redSet := toSet(redAxes)

	// Map each reduction axis k -> spatial axis p being shifted as `p = p + k - r` (with r = (|k|-1)//2).
	type sepPair struct {
		pAx string
		kAx string
		r   int64
	}
	kToPair := map[string]sepPair{}
	usedP := map[string]bool{}
	for _, it := range idxExpr.Items {
		if it.Target == nil || it.Target.Kind != "ident" {
			return nil, false, nil
		}
		pAx := it.Target.Name
		kAx, rVal, ok := matchSamePadShift(it.Expr, pAx, redSet, e, env)
		if !ok || usedP[pAx] {
			return nil, false, nil
		}
		if _, dup := kToPair[kAx]; dup {
			return nil, false, nil
		}
		kSz, err := e.sizeOf(kAx)
		if err != nil || rVal != (kSz-1)/2 {
			return nil, false, nil
		}
		usedP[pAx] = true
		kToPair[kAx] = sepPair{pAx: pAx, kAx: kAx, r: rVal}
	}
	if len(kToPair) != len(redAxes) {
		return nil, false, nil
	}

	// Verify every shifted spatial index has its matching same-padding bounds guard:
	// chained comparison `0 <= p + k - r < |p|`.
	guardedLo := map[string]bool{}
	guardedHi := map[string]bool{}
	for _, g := range guardExprs {
		bin, ok := g.(*syntax.Binary)
		if !ok {
			return nil, false, nil
		}
		if bin.Op == "<=" && isZeroExpr(bin.Left) {
			for kAx, pr := range kToPair {
				if gk, gr, ok := matchSamePadShift(bin.Right, pr.pAx, redSet, e, env); ok && gk == kAx && gr == pr.r {
					guardedLo[pr.pAx] = true
				}
			}
		} else if bin.Op == ">=" && isZeroExpr(bin.Right) {
			for kAx, pr := range kToPair {
				if gk, gr, ok := matchSamePadShift(bin.Left, pr.pAx, redSet, e, env); ok && gk == kAx && gr == pr.r {
					guardedLo[pr.pAx] = true
				}
			}
		} else if bin.Op == "<" {
			if sz, ok := bin.Right.(*syntax.SizeExpr); ok {
				if nm, ok := sz.Expr.(*syntax.Name); ok {
					for kAx, pr := range kToPair {
						if nm.ID == pr.pAx {
							if gk, gr, ok := matchSamePadShift(bin.Left, pr.pAx, redSet, e, env); ok && gk == kAx && gr == pr.r {
								guardedHi[pr.pAx] = true
							}
						}
					}
				}
			}
		} else {
			return nil, false, nil
		}
	}
	for _, pr := range kToPair {
		if !guardedLo[pr.pAx] || !guardedHi[pr.pAx] {
			return nil, false, nil
		}
	}

	// Emit base tensor and 1D kernel factors; verify each kernel depends on exactly one distinct kAx.
	cur, err := e.emitExpr(idxExpr.Tensor, env)
	if err != nil || cur.Kind != "tensor" {
		return nil, false, err
	}
	kToKernel := map[string]*Val{}
	for _, ke := range kernelExprs {
		kv, err := e.emitExpr(ke, env)
		if err != nil || kv.Kind != "tensor" || len(kv.Axes) != 1 {
			return nil, false, err
		}
		kAx := kv.Axes[0]
		if !redSet[kAx] {
			return nil, false, nil
		}
		if _, dup := kToKernel[kAx]; dup {
			return nil, false, nil
		}
		kToKernel[kAx] = kv
	}
	if len(kToKernel) != len(redAxes) {
		return nil, false, nil
	}

	// Success! Apply D sequential native 1D `stablehlo.convolution` passes!
	var passDesc []string
	for _, kAx := range redAxes {
		pr := kToPair[kAx]
		kv := kToKernel[kAx]
		cur, err = e.emitNativeBlur1(cur, kv, map[string][]string{"p": {pr.pAx}})
		if err != nil {
			return nil, false, err
		}
		passDesc = append(passDesc, pr.pAx+"/"+kAx)
	}
	e.notes = append(e.notes, fmt.Sprintf("separable-split: rewrote %dD sum{%s} into %d native 1D stablehlo.convolution passes (%s)",
		len(redAxes), strings.Join(redAxes, " "), len(redAxes), strings.Join(passDesc, ", ")))
	return cur, true, nil
}

func isZeroExpr(ex syntax.Expr) bool {
	if num, ok := ex.(*syntax.Num); ok {
		return num.Text == "0" || num.Text == "0.0"
	}
	return false
}

func flattenAnd(ex syntax.Expr) []syntax.Expr {
	if b, ok := ex.(*syntax.Binary); ok && b.Op == "and" {
		return append(flattenAnd(b.Left), flattenAnd(b.Right)...)
	}
	return []syntax.Expr{ex}
}

// matchSamePadShift matches `p + k - r` (or `(p + k) - r`) where `p == pAx`,
// `k in redSet`, and `r` evaluates statically to an integer radius.
func matchSamePadShift(ex syntax.Expr, pAx string, redSet map[string]bool, e *emitter, env map[string]*Val) (string, int64, bool) {
	b, ok := ex.(*syntax.Binary)
	if !ok || b.Op != "-" {
		return "", 0, false
	}
	add, ok := b.Left.(*syntax.Binary)
	if !ok || add.Op != "+" {
		return "", 0, false
	}
	lNm, ok1 := add.Left.(*syntax.Coordinate)
	rNm, ok2 := add.Right.(*syntax.Coordinate)
	if !ok1 || !ok2 {
		return "", 0, false
	}
	kAx := ""
	if lNm.ID == pAx && redSet[rNm.ID] {
		kAx = rNm.ID
	} else if rNm.ID == pAx && redSet[lNm.ID] {
		kAx = lNm.ID
	} else {
		return "", 0, false
	}
	// Resolve static integer radius `r` (either a constant expr or a local scalar SSA from `r = (|k|-1)//2`).
	if rv, err := e.evalStaticInt(b.Right, env); err == nil {
		return kAx, rv, true
	}
	if rNm, ok := b.Right.(*syntax.Name); ok {
		if rv, ok := e.staticScalars[rNm.ID]; ok {
			return kAx, rv, true
		}
	}
	return "", 0, false
}
