{
  description = "Gufo with the NemoChonk Nano 95B-A7B mixed-width EXL3 extension";
  inputs.gufo.url = "github:gufo-org/gufo/6162ae21b72089262bf14a9a81f08b90fd440f01";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
