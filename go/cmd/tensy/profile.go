package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"

	"tensy/python"
)

// profile runs a function through JAX, whose profiler says how long each operation takes. JAX comes from
// the current Python, which knows the GPUs of this computer, or from uv.
func profile(args []string) {
	dir, err := os.MkdirTemp("", "tensy")
	if err != nil {
		fatal(err)
	}
	defer os.RemoveAll(dir)
	if err := os.CopyFS(dir, python.Files); err != nil {
		fatal(err)
	}
	run := []string{"python3"}
	if exec.Command("python3", "-c", "import importlib.util as u; exit(not u.find_spec('jax'))").Run() != nil {
		if _, err := exec.LookPath("uv"); err != nil {
			fatal(errors.New("tensy profile runs programs with JAX. Install it with pip install jax, or install uv, which fetches it"))
		}
		run = []string{"uv", "run", "--quiet", "--no-project", "--python", "3.12", "--with", "jax>=0.12.2", "python"}
	}
	run = append(append(run, "-B", filepath.Join(dir, "tensy_profile.py")), args...)
	self, err := os.Executable()
	if err != nil {
		fatal(err)
	}
	cmd := exec.Command(run[0], run[1:]...)
	cmd.Env = append(os.Environ(), "PATH="+filepath.Dir(self)+string(os.PathListSeparator)+os.Getenv("PATH"))
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	err = cmd.Run()
	if exit := (*exec.ExitError)(nil); errors.As(err, &exit) {
		os.RemoveAll(dir)
		os.Exit(exit.ExitCode())
	} else if err != nil {
		fatal(err)
	}
}
