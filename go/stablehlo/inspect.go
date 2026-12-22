package stablehlo

import (
	"strings"

	"tensy/precision"
	"tensy/schedule"
	"tensy/syntax"
)

// Inspection records lowering decisions without adding probes or changing the ABI.
type Inspection struct {
	Bindings []BindingDecision
	Schedule map[string]schedule.Decision
}

type BindingDecision struct {
	Source, Name, Context string
	Caller                string `json:",omitempty"`
	CallLine              int    `json:",omitempty"`
	CallCol               int    `json:",omitempty"`
	Line, Col             int    // one-based line and zero-based column of the declaration
	Mode                  precision.Mode
	StorageOnly           bool
	DType                 string
	Axes                  []string
	Dims                  []int64
}

func (e *emitter) bind(name string, site syntax.Span, value *Val) *Val {
	mode := e.bindingMode(name)
	value = e.store(value, mode.Storage)
	e.record(name, site, mode, value, true)
	return value
}

func (e *emitter) record(name string, site syntax.Span, mode precision.Mode, value *Val, storageOnly bool) *BindingDecision {
	if e.inspection == nil || value == nil || value.Kind == "func" {
		return nil
	}
	fn := e.an.Funcs[e.callStack[len(e.callStack)-1]]
	if name == "" {
		name = fn.Node.Name
	}
	d := BindingDecision{Source: fn.Path, Name: name, Line: site.Line, Col: site.Col, Context: e.context, Mode: mode, StorageOnly: storageOnly}
	if value.Kind == "tensor" {
		d.DType = value.DType
		d.Axes = append([]string(nil), value.Axes...)
		d.Dims = append([]int64(nil), value.Dims...)
	}
	e.inspection.Bindings = append(e.inspection.Bindings, d)
	return &e.inspection.Bindings[len(e.inspection.Bindings)-1]
}

func (i *Inspection) schedule(s *schedule.Schedule, sep, bounds string, outputs []LeafSpec) {
	i.Schedule = map[string]schedule.Decision{
		"separable":     {Value: sep, Line: s.Resolve("", "separable").Line},
		"bounds policy": {Value: bounds, Line: s.Resolve("", "bounds").Line},
	}
	for _, out := range outputs {
		if len(out.Axes) == 0 {
			continue
		}
		layout := strings.Join(out.Axes, " ")
		rule := s.Resolve(out.Path, "layout")
		if rule.Value != layout {
			rule = schedule.Decision{Value: layout}
		}
		i.Schedule[out.Path+" layout"] = rule
	}
}
