// Package examples carries the Tensy sources of this folder inside the tensy command.
package examples

import "embed"

//go:embed *.tensy
var Files embed.FS
