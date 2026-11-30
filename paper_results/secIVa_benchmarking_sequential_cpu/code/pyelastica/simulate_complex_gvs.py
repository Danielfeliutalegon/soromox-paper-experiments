"""Generate the calibrated PyElastica comparison for complex GVS."""

from simulate_spatial import simulate


def main(argv=None):
    from pyelastica_rollout import run_gravity

    return run_gravity(simulate, "complex_gvs", argv)


if __name__ == "__main__":
    main()
