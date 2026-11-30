"""Generate the calibrated PyElastica comparison for complex GVS."""

from simulate_spatial import simulate

from pyelastica_rollout import run_gravity


def main(argv=None):
    return run_gravity(simulate, "complex_gvs", argv)


if __name__ == "__main__":
    main()
