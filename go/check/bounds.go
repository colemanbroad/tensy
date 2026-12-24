package check

import (
	"fmt"
	"maps"
	"math/big"

	"tensy/syntax"
)

// Interval represents a closed symbolic integer interval [Lo, Hi] over
// index extents (e.g. `s : Step` has [0, |s| - 1]).
type Interval struct {
	Lo *Poly
	Hi *Poly
}

type BoundsProof int

const (
	BoundsUnknown BoundsProof = iota
	BoundsProvenIn
	BoundsProvenOut
)

func polyEqual(a, b *Poly) bool {
	if a == nil || b == nil {
		return a == b
	}
	return len(a.Sub(b).terms) == 0
}

func polyAsConst(p *Poly) (*big.Rat, bool) {
	if p == nil {
		return nil, false
	}
	if len(p.terms) == 0 {
		return big.NewRat(0, 1), true
	}
	if len(p.terms) == 1 {
		if c, ok := p.terms[""]; ok {
			return c, true
		}
	}
	return nil, false
}

// isNonNegPoly returns true if `p` is guaranteed >= 0 for all positive index extents (>= 1).
func isNonNegPoly(p *Poly) bool {
	if p == nil {
		return false
	}
	if len(p.terms) == 0 {
		return true
	}
	allNonNeg := true
	for _, c := range p.terms {
		if c.Sign() < 0 {
			allNonNeg = false
			break
		}
	}
	if allNonNeg {
		return true
	}
	// Since every index extent >= 1, every non-constant monomial >= 1.
	// If all non-constant coefficients are >= 0 and (sum of all coeffs) >= 0,
	// then p >= sum(coeffs) >= 0 (e.g. |Step| - 1 >= 0).
	sumAll := new(big.Rat)
	for k, c := range p.terms {
		if k != "" && c.Sign() < 0 {
			return false
		}
		sumAll.Add(sumAll, c)
	}
	return sumAll.Sign() >= 0
}

// isNegPoly returns true if `p` is guaranteed < 0 for all index extents >= 1.
func isNegPoly(p *Poly) bool {
	if p == nil {
		return false
	}
	return isNonNegPoly(p.Neg().Sub(ConstInt(1)))
}

func (c *checker) extentPoly(name, path string) *Poly {
	if sz, ok := c.sizeOfAxis(name, path); ok {
		return ConstInt(int64(sz))
	}
	if p, ok := c.curSizeFacts[name]; ok {
		return p
	}
	return Sym(name)
}

// inferInterval computes symbolic integer bounds [Lo, Hi] for an expression.
func (c *checker) inferInterval(expr syntax.Expr, ivEnv map[string]*Interval, path string) *Interval {
	if expr == nil {
		return nil
	}
	switch e := expr.(type) {
	case *syntax.Broadcast:
		return c.inferInterval(e.Body, ivEnv, path)
	case *syntax.Block:
		local := maps.Clone(ivEnv)
		for _, b := range e.Bindings {
			local[b.Name] = c.inferInterval(b.Init, local, path)
		}
		return c.inferInterval(e.Result, local, path)
	case *syntax.Num:
		if n, ok := evalIntLit(e); ok {
			p := ConstInt(int64(n))
			return &Interval{Lo: p, Hi: p}
		}
		return nil
	case *syntax.Coordinate:
		return &Interval{Lo: ConstInt(0), Hi: c.extentPoly(e.ID, path).Sub(ConstInt(1))}
	case *syntax.Name:
		if iv, ok := ivEnv[e.ID]; ok {
			return iv
		}
		_, declared := c.an.DomainsByFile[path][e.ID]
		if declared || c.curLocalDims[e.ID] || c.curLocalDomains[e.ID] != "" {
			p := c.extentPoly(e.ID, path)
			return &Interval{Lo: p, Hi: p}
		}
		return nil
	case *syntax.SizeExpr:
		if nm, ok := e.Expr.(*syntax.Name); ok {
			p := c.extentPoly(nm.ID, path)
			return &Interval{Lo: p, Hi: p}
		}
		return nil
	case *syntax.Unary:
		iv := c.inferInterval(e.Operand, ivEnv, path)
		if iv == nil {
			return nil
		}
		if e.Op == "+" {
			return iv
		}
		if e.Op == "-" {
			return &Interval{Lo: iv.Hi.Neg(), Hi: iv.Lo.Neg()}
		}
		return nil
	case *syntax.Binary:
		l := c.inferInterval(e.Left, ivEnv, path)
		r := c.inferInterval(e.Right, ivEnv, path)
		switch e.Op {
		case "+":
			if l != nil && r != nil {
				return &Interval{Lo: l.Lo.Add(r.Lo), Hi: l.Hi.Add(r.Hi)}
			}
		case "-":
			if l != nil && r != nil {
				return &Interval{Lo: l.Lo.Sub(r.Hi), Hi: l.Hi.Sub(r.Lo)}
			}
		case "%":
			// Non-negative Python/Tensy modulo by a positive constant/size M gives [0, M - 1].
			if r != nil && polyEqual(r.Lo, r.Hi) && isNonNegPoly(r.Lo.Sub(ConstInt(1))) {
				return &Interval{Lo: ConstInt(0), Hi: r.Lo.Sub(ConstInt(1))}
			}
		case "//":
			// Integer floor division by positive constant k when l.Lo >= 0.
			if l != nil && r != nil && isNonNegPoly(l.Lo) {
				if rk, ok := polyAsConst(r.Lo); ok && polyEqual(r.Lo, r.Hi) && rk.Sign() > 0 && rk.IsInt() {
					inv := ConstRat(new(big.Rat).Inv(rk))
					return &Interval{Lo: ConstInt(0), Hi: l.Hi.Mul(inv)}
				}
			}
		}
		return nil
	case *syntax.IfExpr:
		t := c.inferInterval(e.ThenExpr, ivEnv, path)
		f := c.inferInterval(e.ElseExpr, ivEnv, path)
		if t != nil && f != nil {
			if isNonNegPoly(t.Lo.Sub(f.Lo)) && isNonNegPoly(f.Hi.Sub(t.Hi)) {
				return f
			}
			if isNonNegPoly(f.Lo.Sub(t.Lo)) && isNonNegPoly(t.Hi.Sub(f.Hi)) {
				return t
			}
		}
		return nil
	}
	return nil
}

// checkInside rejects a position that misses the axis for every length.
func (c *checker) checkInside(expr syntax.Expr, axis, path string, sp syntax.Span) {
	if c.proveInDomain(expr, axis, c.curIntervals, path) == BoundsProvenOut {
		c.addErr(path, sp, fmt.Sprintf("index for '%s' is always out of bounds", axis))
	}
}

// proveInDomain checks whether `expr` is statically proven to lie in [0, |dom|-1].
func (c *checker) proveInDomain(expr syntax.Expr, axis string, ivEnv map[string]*Interval, path string) BoundsProof {
	iv := c.inferInterval(expr, ivEnv, path)
	if iv == nil {
		return BoundsUnknown
	}
	extent := c.extentPoly(axis, path)
	if isNonNegPoly(iv.Lo) && isNonNegPoly(extent.Sub(ConstInt(1)).Sub(iv.Hi)) {
		return BoundsProvenIn
	}
	if isNegPoly(iv.Hi) || isNonNegPoly(iv.Lo.Sub(extent)) {
		return BoundsProvenOut
	}
	return BoundsUnknown
}
