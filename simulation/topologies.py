"""Service graphs of real microservice demo apps.

Each edge is caller -> callee and was read from the app's own deployment
files or source code (see `source` on each topology). Nothing here is guessed;
services or edges we could not verify are left out and listed in `excluded`.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Topology:
    name: str
    nodes: tuple[str, ...]
    kinds: dict[str, str]                 # node -> "service" | "store"
    calls: tuple[tuple[str, str], ...]    # (caller, callee)
    entry: str                            # where user traffic enters
    source: str
    excluded: tuple[str, ...] = field(default=())
    # Calls the caller survives without (graceful degradation): an error there
    # costs the caller little. These are ASSUMPTIONS to verify against source;
    # the simulator draws the strength of every edge per episode anyway.
    soft: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self):
        known = set(self.nodes)
        for a, b in self.calls:
            if a not in known or b not in known:
                raise ValueError(f"{self.name}: edge {a}->{b} uses an unknown node")
        if self.entry not in known:
            raise ValueError(f"{self.name}: unknown entry {self.entry}")
        for e in self.soft:
            if e not in self.calls:
                raise ValueError(f"{self.name}: soft edge {e} is not a call edge")
        self.callee_order()  # raises if the graph has a cycle

    @property
    def n(self) -> int:
        return len(self.nodes)

    def index(self, node: str) -> int:
        return self.nodes.index(node)

    def callees(self, i: int) -> list[int]:
        return [self.index(b) for a, b in self.calls if a == self.nodes[i]]

    def callers(self, i: int) -> list[int]:
        return [self.index(a) for a, b in self.calls if b == self.nodes[i]]

    def callee_order(self) -> list[int]:
        """Node indices ordered so every callee comes before its callers."""
        order, state = [], {}

        def visit(i):
            if state.get(i) == 1:
                raise ValueError(f"{self.name}: dependency cycle at {self.nodes[i]}")
            if state.get(i) == 2:
                return
            state[i] = 1
            for j in self.callees(i):
                visit(j)
            state[i] = 2
            order.append(i)

        for i in range(self.n):
            visit(i)
        return order

    def edge_index(self) -> list[tuple[int, int]]:
        """Call edges as (caller index, callee index), in `calls` order."""
        return [(self.index(a), self.index(b)) for a, b in self.calls]

    def is_soft(self, k: int) -> bool:
        return self.calls[k] in self.soft

    def depth(self, i: int) -> int:
        """Shortest number of calls from the entry to node i (0 for the entry)."""
        dist, frontier = {self.index(self.entry): 0}, [self.index(self.entry)]
        while frontier:
            nxt = []
            for a in frontier:
                for b in self.callees(a):
                    if b not in dist:
                        dist[b] = dist[a] + 1
                        nxt.append(b)
            frontier = nxt
        return dist.get(i, 0)

    def max_degree(self) -> int:
        return max(len(self.callees(i)) for i in range(self.n))

    def upstream(self, i: int) -> list[int]:
        """i plus every node that calls i directly or indirectly."""
        seen, stack = {i}, [i]
        while stack:
            for j in self.callers(stack.pop()):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return sorted(seen)


# Google microservices-demo ("Online Boutique"), release manifest v0.10.7.
# Edges come from each Deployment's *_ADDR environment variables in
# release/kubernetes-manifests.yaml.
ONLINE_BOUTIQUE = Topology(
    name="online_boutique",
    nodes=(
        "frontend", "checkoutservice", "recommendationservice", "cartservice",
        "productcatalogservice", "currencyservice", "shippingservice",
        "paymentservice", "emailservice", "adservice", "redis-cart",
    ),
    kinds={
        "frontend": "service", "checkoutservice": "service",
        "recommendationservice": "service", "cartservice": "service",
        "productcatalogservice": "service", "currencyservice": "service",
        "shippingservice": "service", "paymentservice": "service",
        "emailservice": "service", "adservice": "service", "redis-cart": "store",
    },
    calls=(
        ("frontend", "productcatalogservice"), ("frontend", "currencyservice"),
        ("frontend", "cartservice"), ("frontend", "recommendationservice"),
        ("frontend", "shippingservice"), ("frontend", "checkoutservice"),
        ("frontend", "adservice"),
        ("checkoutservice", "productcatalogservice"), ("checkoutservice", "shippingservice"),
        ("checkoutservice", "paymentservice"), ("checkoutservice", "emailservice"),
        ("checkoutservice", "currencyservice"), ("checkoutservice", "cartservice"),
        ("recommendationservice", "productcatalogservice"),
        ("cartservice", "redis-cart"),
    ),
    entry="frontend",
    source="GoogleCloudPlatform/microservices-demo release/kubernetes-manifests.yaml (v0.10.7)",
    # Assumption: the frontend logs and skips failed ad and recommendation
    # calls (src/frontend/handlers.go). Verify before relying on it.
    soft=(("frontend", "adservice"), ("frontend", "recommendationservice")),
    excluded=(
        "loadgenerator (traffic generator, not part of the app)",
        "shoppingassistantservice (frontend sets its address but it is not deployed by default)",
    ),
)


# DeathStarBench hotelReservation, as deployed by its kubernetes/ manifests
# (the version Microsoft AIOpsLab runs). Service edges come from
# services/*/server.go; store hostnames come from config.json via cmd/*/main.go.
HOTEL_RESERVATION = Topology(
    name="hotel_reservation",
    nodes=(
        "frontend", "search", "geo", "rate", "profile", "recommendation",
        "user", "reservation",
        "mongodb-geo", "mongodb-rate", "mongodb-profile", "mongodb-recommendation",
        "mongodb-user", "mongodb-reservation",
        "memcached-rate", "memcached-profile", "memcached-reserve",
    ),
    kinds={
        **{s: "service" for s in ("frontend", "search", "geo", "rate", "profile",
                                  "recommendation", "user", "reservation")},
        **{s: "store" for s in ("mongodb-geo", "mongodb-rate", "mongodb-profile",
                                "mongodb-recommendation", "mongodb-user",
                                "mongodb-reservation", "memcached-rate",
                                "memcached-profile", "memcached-reserve")},
    },
    calls=(
        ("frontend", "search"), ("frontend", "profile"), ("frontend", "recommendation"),
        ("frontend", "user"), ("frontend", "reservation"),
        ("search", "geo"), ("search", "rate"),
        ("geo", "mongodb-geo"),
        ("rate", "mongodb-rate"), ("rate", "memcached-rate"),
        ("profile", "mongodb-profile"), ("profile", "memcached-profile"),
        ("recommendation", "mongodb-recommendation"),
        ("user", "mongodb-user"),
        ("reservation", "mongodb-reservation"), ("reservation", "memcached-reserve"),
    ),
    entry="frontend",
    # Assumption: services fall back to MongoDB when memcached fails.
    soft=(("rate", "memcached-rate"), ("profile", "memcached-profile"),
          ("reservation", "memcached-reserve")),
    source="delimitrou/DeathStarBench hotelReservation: services/*/server.go, cmd/*/main.go, config.json",
    excluded=(
        "review, attractions (in the source tree but have no kubernetes/ manifests)",
        "consul (service discovery) and jaeger (tracing): infrastructure, not modeled",
    ),
)


# Train-Ticket (FudanSELab): the 42 ts-* containers in its docker-compose.yml
# (the README says 41 microservices; the UI dashboard is the 42nd). Its call
# edges have NOT been verified yet, so it is not a runnable topology.
TRAIN_TICKET_SERVICES = (
    "ts-ui-dashboard", "ts-auth-service", "ts-user-service",
    "ts-verification-code-service", "ts-route-service", "ts-contacts-service",
    "ts-order-service", "ts-order-other-service", "ts-config-service",
    "ts-station-service", "ts-train-service", "ts-travel-service",
    "ts-travel2-service", "ts-preserve-service", "ts-preserve-other-service",
    "ts-basic-service", "ts-ticketinfo-service", "ts-price-service",
    "ts-notification-service", "ts-security-service", "ts-inside-payment-service",
    "ts-execute-service", "ts-payment-service", "ts-rebook-service",
    "ts-cancel-service", "ts-assurance-service", "ts-seat-service",
    "ts-travel-plan-service", "ts-ticket-office-service", "ts-news-service",
    "ts-voucher-service", "ts-food-map-service", "ts-route-plan-service",
    "ts-food-service", "ts-consign-service", "ts-consign-price-service",
    "ts-admin-basic-info-service", "ts-admin-order-service",
    "ts-admin-route-service", "ts-admin-travel-service", "ts-admin-user-service",
    "ts-avatar-service",
)


TOPOLOGIES = {t.name: t for t in (ONLINE_BOUTIQUE, HOTEL_RESERVATION)}
