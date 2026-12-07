ARG AXIS_IMAGE=ghcr.io/al3x3n0/kdbc-axis-research:latest
ARG BASE_IMAGE=ghcr.io/al3x3n0/kdbc-sandbox-base:latest
FROM ${AXIS_IMAGE} AS axis
FROM ${BASE_IMAGE}
COPY --from=axis /usr/local/bin/axis /usr/local/bin/axis
COPY --from=axis /etc/axis-build-rev /etc/axis-build-rev
RUN axis --version && clang --version && python3 --version
