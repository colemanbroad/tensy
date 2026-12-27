package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
)

// Ctrl-C must jump to the last picture and give the cursor back.
func TestPlay(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	screen := os.Stdout
	os.Stdout = w
	play(11, func(i int64) string {
		if i == 0 {
			if self, err := os.FindProcess(os.Getpid()); err != nil || self.Signal(os.Interrupt) != nil {
				t.Error("cannot interrupt the film")
			}
		}
		return fmt.Sprintf("[t=%d]\npicture\n", i)
	})
	os.Stdout = screen
	w.Close()
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	want := "\x1b[?25l\x1b[?2026h[t=0]\x1b[K\npicture\n\x1b[?2026l\x1b[?2026h\x1b[2F[t=10]\x1b[K\npicture\n\x1b[?2026l\x1b[?25h"
	if got := string(out); !strings.HasSuffix(got, want) {
		t.Errorf("got\n%q\nnot\n%q", got, want)
	}
}
