package stablehlo

import (
	"fmt"
	"strconv"
	"strings"
	"tensy/policy"
)

// probeSpec is a parsed external probe pattern like:
//   - "gptloss/gpt2/xl"
//   - "**/softmax/ex"
//   - "f/(g|r)/h/x[l=0]"
type probeSpec struct {
	Raw      string
	Segments []string         // path segments split by "/"
	Slices   map[string]int64 // optional trailing [ax=idx, ...] slice picks
	Matched  bool
}

func parseProbeSpec(raw string) (*probeSpec, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, fmt.Errorf("empty probe pattern")
	}
	slices := map[string]int64{}
	if br := strings.IndexByte(s, '['); br >= 0 {
		if !strings.HasSuffix(s, "]") {
			return nil, fmt.Errorf("probe %q: unclosed '['", raw)
		}
		inner := strings.TrimSpace(s[br+1 : len(s)-1])
		s = strings.TrimSpace(s[:br])
		for _, part := range strings.FieldsFunc(inner, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' }) {
			if part == "" {
				continue
			}
			kv := strings.SplitN(part, "=", 2)
			if len(kv) != 2 {
				return nil, fmt.Errorf("probe %q: invalid slice %q (expected ax=int)", raw, part)
			}
			iv, err := strconv.ParseInt(strings.TrimSpace(kv[1]), 10, 64)
			if err != nil {
				return nil, fmt.Errorf("probe %q: invalid slice index in %q", raw, part)
			}
			slices[strings.TrimSpace(kv[0])] = iv
		}
	}
	segs := strings.Split(s, "/")
	var clean []string
	for _, seg := range segs {
		seg = strings.TrimSpace(seg)
		if seg != "" {
			clean = append(clean, seg)
		}
	}
	if len(clean) == 0 {
		return nil, fmt.Errorf("probe %q: empty path", raw)
	}
	return &probeSpec{Raw: raw, Segments: clean, Slices: slices}, nil
}

// MatchProbePattern reports whether `pattern` matches `fullPath` (e.g. "gptloss/gpt2/xl").
func MatchProbePattern(pattern, fullPath string) bool {
	sp, err := parseProbeSpec(pattern)
	if err != nil {
		return false
	}
	return policy.MatchSegments(sp.Segments, strings.Split(fullPath, "/"))
}

// maybeRecordProbe captures any intermediate value matching an external probe pattern.
func (e *emitter) maybeRecordProbe(localName string, val *Val) {
	if len(e.probes) == 0 || val == nil || e.indent != "    " {
		return
	}
	pathSegs := make([]string, len(e.callStack)+1)
	copy(pathSegs, e.callStack)
	pathSegs[len(e.callStack)] = localName
	fullPath := strings.Join(pathSegs, "/")

	for _, ps := range e.probes {
		if !policy.MatchSegments(ps.Segments, pathSegs) {
			continue
		}
		ps.Matched = true
		captured := val
		// Apply any constant slice picks requested on the probe path (e.g. `[l=0]`).
		for ax, idx := range ps.Slices {
			if captured.Kind == "tensor" && idxStr(captured.Axes, ax) >= 0 {
				if sliced, err := e.sliceConstAxis(captured, ax, idx); err == nil {
					captured = sliced
				}
			}
		}
		key := "probe:" + fullPath
		if len(ps.Slices) > 0 {
			var parts []string
			for ax, idx := range ps.Slices {
				parts = append(parts, fmt.Sprintf("%s=%d", ax, idx))
			}
			key += "[" + strings.Join(parts, ",") + "]"
		}
		if e.probeSeen[key] {
			continue
		}
		e.probeSeen[key] = true
		leaves, specs := captured.FlattenLeaves(key)
		e.probeLeaves = append(e.probeLeaves, leaves...)
		e.probeSpecs = append(e.probeSpecs, specs...)
	}
}

func (e *emitter) sliceConstAxis(v *Val, ax string, idx int64) (*Val, error) {
	pos := idxStr(v.Axes, ax)
	if pos < 0 {
		return v, nil
	}
	if idx < 0 {
		idx += v.Dims[pos]
	}
	if idx < 0 || idx >= v.Dims[pos] {
		return nil, fmt.Errorf("probe slice %s=%d out of range [0, %d)", ax, idx, v.Dims[pos])
	}
	idxVal := e.constInt(idx)
	return e.dynamicSliceDropAxis(v, ax, idxVal)
}
