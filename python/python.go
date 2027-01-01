// Package python carries the profiler of this folder inside the tensy command.
package python

import "embed"

//go:embed tensy.py tensy_profile.py tensy_types.py
var Files embed.FS
