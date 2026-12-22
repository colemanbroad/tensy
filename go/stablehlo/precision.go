package stablehlo

import (
	"fmt"

	"tensy/precision"
	"tensy/syntax"
)

func floating(dt string) bool { return dt == "bf16" || dt == "f32" || dt == "f64" }

// Convert only floating leaves. Records can also contain masks and coordinates.
func (e *emitter) store(v *Val, dt string) *Val {
	if e.precision == nil || v == nil {
		return v
	}
	out := *v
	switch v.Kind {
	case "struct":
		out.Fields = make(map[string]*Val, len(v.Fields))
		for _, k := range v.FieldOrd {
			out.Fields[k] = e.store(v.Fields[k], dt)
		}
	case "tuple":
		out.TupleVals = make([]*Val, len(v.TupleVals))
		for i, t := range v.TupleVals {
			out.TupleVals[i] = e.store(t, dt)
		}
	default:
		if floating(v.DType) {
			return e.convert(v, dt)
		}
		return v
	}
	return &out
}

func (e *emitter) bindingMode(name string) precision.Mode {
	if e.precision == nil || name == "" {
		return e.mode
	}
	return e.precision.At(append(e.callStack, name), e.mode)
}

// A binding governs its RHS, including calls evaluated there. Restore the
// enclosing mode before lowering siblings. Tuple members share the RHS.
func (e *emitter) assignment(s *syntax.AssignStmt, env map[string]*Val) (*Val, error) {
	if e.precision == nil && e.inspection == nil {
		return e.emitExpr(s.Value, env)
	}
	saved := e.mode
	e.mode = e.bindingMode(exprLHSName(s.Target))
	defer func() { e.mode = saved }()
	v, err := e.emitExpr(s.Value, env)
	if err != nil {
		return nil, err
	}
	if tup, ok := s.Target.(*syntax.TupleExpr); ok && v.Kind == "tuple" {
		out := *v
		out.TupleVals = append([]*Val(nil), v.TupleVals...)
		for i, item := range tup.Items {
			if i < len(v.TupleVals) {
				out.TupleVals[i] = e.bind(exprLHSName(item), item.GetSpan(), v.TupleVals[i])
			}
		}
		return &out, nil
	}
	v = e.store(v, e.mode.Storage)
	e.record(exprLHSName(s.Target), s.Target.GetSpan(), e.mode, v, false)
	return v, nil
}

// Apply the same scope rules to ordinary calls and native kernels.
func (e *emitter) enter(name string, site syntax.Span) func() {
	parent := e.context
	if e.inspection != nil {
		if parent == "" {
			e.context = name
		} else {
			e.context = fmt.Sprintf("%s → %s@%d:%d", parent, name, site.Line, site.Col+1)
		}
	}
	saved := e.mode
	e.callStack = append(e.callStack, name)
	e.mode = e.precision.At(e.callStack, saved)
	return func() { e.context = parent; e.mode = saved; e.callStack = e.callStack[:len(e.callStack)-1] }
}

// Native convolutions use a common input/output type. Round operands to
// compute precision before promoting them for accumulation.
func (e *emitter) convOperand(v *Val) *Val {
	return e.convert(e.convert(v, e.mode.Compute), e.mode.Accumulate)
}
