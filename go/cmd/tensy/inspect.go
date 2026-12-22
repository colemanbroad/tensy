package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"tensy/check"
	"tensy/schedule"
	"tensy/stablehlo"
)

// Hash the actual compilation inputs, before AD rewrites the source.
type snapshot struct {
	*stablehlo.Inspection
	Entry, Host, PrecisionFile, ScheduleFile string
	Inputs                                   map[string]string
	Notes                                    []string
}

func (s *snapshot) input(path, text string) string {
	if path == "" {
		return ""
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	s.Inputs[abs] = fmt.Sprintf("%x", sha256.Sum256([]byte(text)))
	return abs
}

func (s *snapshot) write(files []check.SourceFile, sched *schedule.Schedule, expand, remat bool) error {
	paths := map[string]string{}
	for _, f := range files {
		paths[f.Path] = s.input(f.Path, f.Src)
	}
	for i, b := range s.Bindings {
		s.Bindings[i].Source = paths[b.Source]
		s.Bindings[i].Caller = paths[b.Caller]
	}
	if expand {
		rule := sched.Resolve(s.Entry, "checkpoint")
		if remat {
			rule.Value = "recompute"
		} else {
			rule.Value = "save"
		}
		s.Schedule["AD checkpoint"] = rule
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(s)
}
