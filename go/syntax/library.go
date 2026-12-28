package syntax

import (
	"path/filepath"
	"slices"

	"tensy/examples"
)

// Library is the path of the standard library inside the command.
const Library = "stdlib.tensy"

func isLibrary(path string) bool { return filepath.Base(path) == Library }

// WithLibrary puts the standard library before files that lack one.
func WithLibrary(files []*File) []*File {
	if slices.ContainsFunc(files, func(f *File) bool { return isLibrary(f.Path) }) {
		return files
	}
	src, err := examples.Files.ReadFile(Library)
	if err != nil {
		panic(err)
	}
	return append([]*File{Parse(Library, string(src))}, files...)
}

// Homes lists the files that define each function or type.
type Homes map[string][]string

func FindHomes(files []*File) Homes {
	h := Homes{}
	for _, f := range files {
		for _, r := range f.Records {
			h[r.ID] = append(h[r.ID], f.Path)
		}
		for _, fn := range f.Funcs {
			h[fn.ID] = append(h[fn.ID], f.Path)
		}
	}
	return h
}

// Key tells the function or type that a name means from all others. A file's own come
// first, then the standard library's, then those of other files.
func (h Homes) Key(n Name) string {
	files := h[n.ID]
	if len(files) < 2 && n.ID != "main" {
		return n.ID
	}
	if i := slices.IndexFunc(files, isLibrary); i >= 0 && !slices.Contains(files, n.File) {
		return files[i] + " " + n.ID
	}
	return n.File + " " + n.ID
}

// Find returns the function that a command names. The standard library comes last.
func Find(files []*File, name string) (found *Func) {
	for _, f := range files {
		for _, fn := range f.Funcs {
			if fn.ID == name && (found == nil || isLibrary(found.File)) {
				found = fn
			}
		}
	}
	return found
}
