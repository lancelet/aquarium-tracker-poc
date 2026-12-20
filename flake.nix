{
  description = "Aquarium tracker POC: tools for fetching and preparing footage";

  # nixos-unstable, because yt-dlp has to keep pace with YouTube. The exact
  # revision is pinned in flake.lock; run `nix flake update` if downloads
  # start failing with extractor errors.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
        "x86_64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # Keep in sync with the require_tools call in scripts/fetch-footage.sh.
          packages = with pkgs; [
            bash
            coreutils
            deno # JavaScript runtime yt-dlp needs for YouTube
            ffmpeg
            git
            jq
            yt-dlp

            # For the marking app in mark/.
            cargo
            rustc
            rustfmt
            clippy
            libiconv

            # Development aids, not needed by the scripts themselves.
            nixfmt
            shellcheck
          ];
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
