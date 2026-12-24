package stablehlo

import (
	"fmt"

	"tensy/syntax"
)

// emitWildcardReduce lowers `*` reductions (design/records.md):
//   - `sum{*} x` / `mean{*} x` / `max{*} x` / `min{*} x` / `prod{*} x`:
//     reduces over EVERY axis of tensor `x`.
//   - `sum{k ; *} g.k ^ 2` / `sum{k ; *} a.k * b.k`:
//     iterates over every leaf field `k` of the struct(s) accessed via `.k`,
//     reduces each leaf over ALL of its axes, and combines across all leaves!
func (e *emitter) emitWildcardReduce(ex *syntax.ReduceExpr, redAxes []string, env map[string]*Val) (*Val, error) {
	memberVar := ""
	for _, ax := range redAxes {
		if ax != "*" {
			memberVar = ax
			break
		}
	}

	// Case 1: Plain tensor all-axes reduction (`sum{*} x`, `max{*} x`, ...)
	if memberVar == "" {
		bv, err := e.emitExpr(ex.Body, env)
		if err != nil {
			return nil, err
		}
		if bv.Kind == "struct" {
			// Also allow `sum{*} g` directly on a struct by flattening leaves!
			return e.reduceStructLeaves(ex.Op, bv)
		}
		if len(bv.Axes) == 0 {
			return bv, nil
		}
		return e.emitReduce(ex.Op, bv, bv.Axes)
	}

	// Case 2: Record member-wildcard reduction (`sum{k ; *} g.k ^ 2`, `sum{k ; *} a.k * b.k`)
	// Collect all distinct struct values accessed via `.memberVar` in `ex.Body`.
	var structs []*Val
	seen := map[*Val]bool{}
	var findStructs func(expr syntax.Expr) error
	findStructs = func(expr syntax.Expr) error {
		if expr == nil {
			return nil
		}
		switch v := expr.(type) {
		case *syntax.MemberExpr:
			if v.Attr == memberVar {
				ov, err := e.emitExpr(v.Obj, env)
				if err != nil {
					return err
				}
				if ov.Kind == "struct" && !seen[ov] {
					seen[ov] = true
					structs = append(structs, ov)
				}
				return nil
			}
			return findStructs(v.Obj)
		case *syntax.Unary:
			return findStructs(v.Operand)
		case *syntax.Binary:
			if err := findStructs(v.Left); err != nil {
				return err
			}
			return findStructs(v.Right)
		case *syntax.Contract:
			if err := findStructs(v.Left); err != nil {
				return err
			}
			return findStructs(v.Right)
		case *syntax.IfExpr:
			if err := findStructs(v.Cond); err != nil {
				return err
			}
			if err := findStructs(v.ThenExpr); err != nil {
				return err
			}
			return findStructs(v.ElseExpr)
		case *syntax.CallExpr:
			for _, a := range v.Args {
				if err := findStructs(a); err != nil {
					return err
				}
			}
		case *syntax.IndexExpr:
			return findStructs(v.Tensor)
		case *syntax.ReduceExpr:
			return findStructs(v.Body)
		}
		return nil
	}
	if err := findStructs(ex.Body); err != nil {
		return nil, err
	}
	if len(structs) == 0 {
		return nil, fmt.Errorf("record wildcard reduction '%s{%s ; *}' found no struct accessed via '.%s'", ex.Op, memberVar, memberVar)
	}

	// Flatten leaves of every referenced struct and ensure leaf counts align.
	leafLists := make([][]*Val, len(structs))
	nLeaves := -1
	for i, sv := range structs {
		lvs, _ := sv.FlattenLeaves("")
		if nLeaves < 0 {
			nLeaves = len(lvs)
		} else if len(lvs) != nLeaves {
			return nil, fmt.Errorf("record wildcard reduction: mismatched struct leaf counts (%d vs %d)", nLeaves, len(lvs))
		}
		leafLists[i] = lvs
	}
	if nLeaves == 0 {
		return nil, fmt.Errorf("record wildcard reduction: struct has no tensor leaves")
	}

	savedMember := e.wildMember
	savedLeaves := e.wildLeaves
	defer func() {
		e.wildMember = savedMember
		e.wildLeaves = savedLeaves
	}()

	leafOp := ex.Op
	if leafOp == "mean" {
		leafOp = "sum"
	}

	var acc *Val
	var totalElems int64
	for li := 0; li < nLeaves; li++ {
		e.wildMember = memberVar
		e.wildLeaves = map[*Val]*Val{}
		for si, sv := range structs {
			e.wildLeaves[sv] = leafLists[si][li]
		}
		lv, err := e.emitExpr(ex.Body, env)
		if err != nil {
			return nil, err
		}
		totalElems += prodInt64(lv.Dims)
		var reduced *Val
		if len(lv.Axes) == 0 {
			reduced = lv
		} else {
			reduced, err = e.emitReduce(leafOp, lv, lv.Axes)
			if err != nil {
				return nil, err
			}
		}
		if acc == nil {
			acc = reduced
		} else {
			acc, err = e.combineScalar(leafOp, acc, reduced)
			if err != nil {
				return nil, err
			}
		}
	}
	if ex.Op == "mean" {
		denom := e.constFloat(float64(totalElems), acc.DType)
		return e.emitBinaryOp("/", acc, denom)
	}
	return acc, nil
}

func (e *emitter) reduceStructLeaves(op string, sv *Val) (*Val, error) {
	leaves, _ := sv.FlattenLeaves("")
	if len(leaves) == 0 {
		return nil, fmt.Errorf("struct %s has no tensor leaves", sv.TypeName)
	}
	leafOp := op
	if leafOp == "mean" {
		leafOp = "sum"
	}
	var acc *Val
	var totalElems int64
	for _, lv := range leaves {
		totalElems += prodInt64(lv.Dims)
		var red *Val
		var err error
		if len(lv.Axes) == 0 {
			red = lv
		} else {
			red, err = e.emitReduce(leafOp, lv, lv.Axes)
			if err != nil {
				return nil, err
			}
		}
		if acc == nil {
			acc = red
		} else {
			acc, err = e.combineScalar(leafOp, acc, red)
			if err != nil {
				return nil, err
			}
		}
	}
	if op == "mean" {
		denom := e.constFloat(float64(totalElems), acc.DType)
		return e.emitBinaryOp("/", acc, denom)
	}
	return acc, nil
}

func (e *emitter) combineScalar(op string, a, b *Val) (*Val, error) {
	switch op {
	case "sum":
		return e.emitBinaryOp("+", a, b)
	case "any":
		return e.emitBinaryOp("or", a, b)
	case "all":
		return e.emitBinaryOp("and", a, b)
	case "prod":
		return e.emitBinaryOp("*", a, b)
	case "max":
		out := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.maximum %s, %s : %s", out, a.SSA, b.SSA, a.MLIRType()))
		return &Val{Kind: "tensor", SSA: out, DType: a.DType}, nil
	case "min":
		out := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.minimum %s, %s : %s", out, a.SSA, b.SSA, a.MLIRType()))
		return &Val{Kind: "tensor", SSA: out, DType: a.DType}, nil
	default:
		return nil, fmt.Errorf("unsupported wildcard reduction op %q", op)
	}
}
