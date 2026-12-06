package device

import (
	"bufio"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/openfluke/welvet/runtime/accel"
)

// Profile captures the native machine identity and probed Welvet backends.
type Profile struct {
	DeviceID      string       `json:"device_id"`
	Hostname      string       `json:"hostname,omitempty"`
	OS            string       `json:"os"`
	Arch          string       `json:"arch"`
	GoVersion     string       `json:"go_version"`
	WelvetVersion string       `json:"welvet_version"`
	CPUModel      string       `json:"cpu_model"`
	CPUCores      int          `json:"cpu_cores"`
	RAMGiB        float64      `json:"ram_gib"`
	GPUs          []string     `json:"gpus,omitempty"`
	Backends      []accel.Info `json:"backends"`
	UpdatedAt     string       `json:"updated_at"`
}

// Detect inspects the current host and probes all Welvet backends.
func Detect(overrideID string) Profile {
	host, _ := os.Hostname()
	cpuModel := detectCPUModel()
	ramGiB := detectRAMGiB()
	gpus := detectGPUs()
	backends := accel.Probe()

	id := strings.TrimSpace(overrideID)
	if id == "" {
		id = defaultDeviceID(runtime.GOOS, runtime.GOARCH, cpuModel, gpus)
	}
	id = sanitizeID(id)

	return Profile{
		DeviceID:      id,
		Hostname:      host,
		OS:            runtime.GOOS,
		Arch:          runtime.GOARCH,
		GoVersion:     runtime.Version(),
		WelvetVersion: DetectWelvetVersion(),
		CPUModel:      cpuModel,
		CPUCores:      runtime.NumCPU(),
		RAMGiB:        ramGiB,
		GPUs:          gpus,
		Backends:      backends,
		UpdatedAt:     time.Now().UTC().Format(time.RFC3339),
	}
}

// AvailableBackendIDs returns the IDs of all backends reported as available by accel.Probe.
func (p Profile) AvailableBackendIDs() []string {
	var out []string
	for _, b := range p.Backends {
		if b.Available {
			out = append(out, b.ID)
		}
	}
	return out
}

// DetectWelvetVersion reads the linked github.com/openfluke/welvet module version.
func DetectWelvetVersion() string {
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, dep := range bi.Deps {
			if dep.Path == "github.com/openfluke/welvet" {
				v := dep.Version
				if dep.Replace != nil && dep.Replace.Version != "" {
					v = dep.Replace.Version
				}
				if v != "" && v != "(devel)" {
					return v
				}
			}
		}
	}
	return "v1.8.0"
}

func defaultDeviceID(goos, goarch, cpu string, gpus []string) string {
	hw := ""
	if len(gpus) > 0 {
		hw = shortenHardware(gpus[0])
	}
	if hw == "" {
		hw = shortenHardware(cpu)
	}
	if hw == "" {
		hw = "host"
	}
	return goos + "-" + goarch + "-" + hw
}

func shortenHardware(s string) string {
	s = strings.ToLower(s)
	replacements := []string{
		"nvidia geforce ", "",
		"nvidia ", "",
		"amd radeon ", "",
		"amd ryzen ", "ryzen-",
		"intel(r) core(tm) ", "intel-",
		"intel(r) ", "intel-",
		"apple ", "apple-",
		"qualcomm ", "qcom-",
		" processor", "",
		" cpu", "",
		" graphics", "",
	}
	for i := 0; i < len(replacements); i += 2 {
		s = strings.ReplaceAll(s, replacements[i], replacements[i+1])
	}
	if idx := strings.Index(s, "@"); idx > 0 {
		s = s[:idx]
	}
	s = sanitizeID(s)
	if len(s) > 32 {
		s = strings.TrimRight(s[:32], "-")
	}
	return s
}

var nonID = regexp.MustCompile(`[^a-z0-9-]+`)
var multiDash = regexp.MustCompile(`-+`)

func sanitizeID(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = nonID.ReplaceAllString(s, "-")
	s = multiDash.ReplaceAllString(s, "-")
	s = strings.Trim(s, "-")
	if s == "" {
		return "unknown-device"
	}
	return s
}

func detectCPUModel() string {
	switch runtime.GOOS {
	case "linux", "android":
		f, err := os.Open("/proc/cpuinfo")
		if err == nil {
			defer f.Close()
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				line := sc.Text()
				if strings.HasPrefix(line, "model name") || strings.HasPrefix(line, "Hardware") {
					if parts := strings.SplitN(line, ":", 2); len(parts) == 2 {
						return strings.TrimSpace(parts[1])
					}
				}
			}
		}
	case "darwin":
		if out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
			if s := strings.TrimSpace(string(out)); s != "" {
				return s
			}
		}
	case "windows":
		if out, err := exec.Command("wmic", "cpu", "get", "name").Output(); err == nil {
			lines := strings.Split(strings.TrimSpace(string(out)), "\n")
			if len(lines) >= 2 {
				return strings.TrimSpace(lines[1])
			}
		}
	}
	return runtime.GOARCH + " CPU"
}

func detectRAMGiB() float64 {
	switch runtime.GOOS {
	case "linux", "android":
		f, err := os.Open("/proc/meminfo")
		if err == nil {
			defer f.Close()
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				line := sc.Text()
				if strings.HasPrefix(line, "MemTotal:") {
					fields := strings.Fields(line)
					if len(fields) >= 2 {
						if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
							return kb / (1024.0 * 1024.0)
						}
					}
				}
			}
		}
	case "darwin":
		if out, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
			if b, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64); err == nil {
				return b / (1024.0 * 1024.0 * 1024.0)
			}
		}
	}
	return 0
}

func detectGPUs() []string {
	var gpus []string
	seen := map[string]bool{}
	add := func(name string) {
		name = strings.TrimSpace(name)
		if name != "" && !seen[name] {
			seen[name] = true
			gpus = append(gpus, name)
		}
	}

	// NVIDIA via nvidia-smi
	if out, err := exec.Command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").Output(); err == nil {
		for _, line := range strings.Split(string(out), "\n") {
			add(line)
		}
	}

	// macOS GPU via system_profiler
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("system_profiler", "SPDisplaysDataType").Output(); err == nil {
			for _, line := range strings.Split(string(out), "\n") {
				line = strings.TrimSpace(line)
				if strings.HasPrefix(line, "Chipset Model:") {
					add(strings.TrimPrefix(line, "Chipset Model:"))
				}
			}
		}
	}

	// Linux fallback via lspci if nothing found yet
	if len(gpus) == 0 && runtime.GOOS == "linux" {
		if out, err := exec.Command("lspci").Output(); err == nil {
			for _, line := range strings.Split(string(out), "\n") {
				if strings.Contains(line, "VGA compatible controller:") || strings.Contains(line, "3D controller:") {
					if idx := strings.Index(line, "controller:"); idx >= 0 {
						add(line[idx+len("controller:"):])
					}
				}
			}
		}
	}

	return gpus
}
