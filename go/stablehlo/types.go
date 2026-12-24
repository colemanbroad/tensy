package stablehlo

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"tensy/check"
	"tensy/syntax"
)

// Val represents a compile-time value in StableHLO emission:
// either a concrete SSA tensor, a struct of Vals, a tuple of Vals, or a compile-time function value.
type Val struct {
	Kind        string            // "tensor", "struct", "tuple", "components", "func"
	SSA         string            // for "tensor"
	Axes        []string          // axis names (for tensor, or outer axes for struct)
	Dims        []int64           // axis sizes matching Axes
	DType       string            // "bf16", "f32", "f64", "i64", "i1"
	TypeName    string            // struct type name for "struct"
	FieldOrd    []string          // deterministic field order for "struct"
	Fields      map[string]*Val   // for "struct"
	TupleVals   []*Val            // for "tuple" or "components"
	FnInfo      *check.FuncInfo   // for "func" (compile-time function argument)
	FnInDims    []syntax.DimArg   // pre-bound positional dims on a function value
	FnNamedDims []syntax.NamedDim // pre-bound named dims on a function value
}

// LeafSpec describes one flattened input or output tensor of `@main`.
type LeafSpec struct {
	Path  string // e.g. "p.bl.n1.g" or "tk" or "out"
	Axes  []string
	Dims  []int64
	DType string
}

// CompiledModule holds the emitted StableHLO MLIR text and flat I/O layout.
type CompiledModule struct {
	MLIR            string
	Inputs          []LeafSpec
	Outputs         []LeafSpec // main outputs followed by any probed intermediate leaves
	MainOutputCount int        // number of leading Outputs belonging to the entry function return
	Probes          []LeafSpec // subset of Outputs captured via Options.Probes
	UnmatchedProbes []string   // soft error: probe patterns that matched no binding
	DefaultSchedule string     // editable default schedule lockfile reflecting compiler decisions
	Notes           []string   // compiler rewrite / optimization notes
}

// FlattenLeaves walks a Val deterministically and appends all tensor leaves.
func (v *Val) FlattenLeaves(prefix string) ([]*Val, []LeafSpec) {
	switch v.Kind {
	case "tensor":
		return []*Val{v}, []LeafSpec{{
			Path:  prefix,
			Axes:  append([]string{}, v.Axes...),
			Dims:  append([]int64{}, v.Dims...),
			DType: v.DType,
		}}
	case "struct":
		var vals []*Val
		var specs []LeafSpec
		for _, fn := range v.FieldOrd {
			subPrefix := fn
			if prefix != "" {
				subPrefix = prefix + "." + fn
			}
			vs, ss := v.Fields[fn].FlattenLeaves(subPrefix)
			vals = append(vals, vs...)
			specs = append(specs, ss...)
		}
		return vals, specs
	case "tuple":
		var vals []*Val
		var specs []LeafSpec
		for i, it := range v.TupleVals {
			subPrefix := fmt.Sprintf("%s_%d", prefix, i)
			vs, ss := it.FlattenLeaves(subPrefix)
			vals = append(vals, vs...)
			specs = append(specs, ss...)
		}
		return vals, specs
	}
	return nil, nil
}

// CloneWithSSAs rebuilds the Val tree replacing leaf SSAs from `ssas`.
func (v *Val) CloneWithSSAs(ssas []string) (*Val, int) {
	switch v.Kind {
	case "tensor":
		cp := *v
		cp.SSA = ssas[0]
		return &cp, 1
	case "struct":
		out := &Val{
			Kind: "struct", Axes: append([]string{}, v.Axes...), Dims: append([]int64{}, v.Dims...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		used := 0
		for _, fn := range v.FieldOrd {
			sub, n := v.Fields[fn].CloneWithSSAs(ssas[used:])
			out.Fields[fn] = sub
			used += n
		}
		return out, used
	case "tuple":
		out := &Val{Kind: "tuple", TupleVals: make([]*Val, len(v.TupleVals))}
		used := 0
		for i, it := range v.TupleVals {
			sub, n := it.CloneWithSSAs(ssas[used:])
			out.TupleVals[i] = sub
			used += n
		}
		return out, used
	}
	return v, 0
}

func mlirType(dims []int64, dtype string) string {
	if len(dims) == 0 {
		return "tensor<" + dtype + ">"
	}
	parts := make([]string, len(dims)+1)
	for i, d := range dims {
		parts[i] = strconv.FormatInt(d, 10)
	}
	parts[len(dims)] = dtype
	return "tensor<" + strings.Join(parts, "x") + ">"
}

func (v *Val) MLIRType() string { return mlirType(v.Dims, v.DType) }

func formatFloatLit(val float64, dtype string) string {
	if math.IsInf(val, -1) {
		if dtype == "f64" {
			return "0xFFF0000000000000"
		}
		return "0xFF800000"
	}
	if math.IsInf(val, 1) {
		if dtype == "f64" {
			return "0x7FF0000000000000"
		}
		return "0x7F800000"
	}
	if dtype == "f64" {
		return strconv.FormatFloat(val, 'e', 16, 64)
	}
	return strconv.FormatFloat(float64(float32(val)), 'e', 8, 32)
}

func formatIntList(xs []int64) string {
	parts := make([]string, len(xs))
	for i, x := range xs {
		parts[i] = strconv.FormatInt(x, 10)
	}
	return strings.Join(parts, ", ")
}

func formatIntSlice(xs []int) string {
	parts := make([]string, len(xs))
	for i, x := range xs {
		parts[i] = strconv.Itoa(x)
	}
	return strings.Join(parts, ", ")
}

func prodInt64(xs []int64) int64 {
	p := int64(1)
	for _, x := range xs {
		p *= x
	}
	return p
}
