package syntax

import (
	"path/filepath"
	"slices"

	"tensy/examples"
)

// Library is the path of the standard library inside the command.
const Library = "stdlib.tensy"

// WithLibrary puts the standard library before files that lack one, so a name
// defined again is an error in those files.
func WithLibrary(files []*File) []*File {
	if slices.ContainsFunc(files, func(f *File) bool { return filepath.Base(f.Path) == Library }) {
		return files
	}
	src, err := examples.Files.ReadFile(Library)
	if err != nil {
		panic(err)
	}
	return append([]*File{Parse(Library, string(src))}, files...)
}
