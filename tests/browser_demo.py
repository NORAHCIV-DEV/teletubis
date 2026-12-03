"""Validación visual de la demostración local mediante Chromium."""
from pathlib import Path

from playwright.sync_api import sync_playwright, expect


def main():
    output = Path("browser-evidence")
    output.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://localhost:5173")
        expect(page.get_by_role("heading", name="Monitoreo de Deslizamientos")).to_be_visible()
        expect(page.locator("body")).to_have_css("background-color", "rgb(15, 23, 42)")
        values = {"precipitacion_24h_mm":"10", "precipitacion_3d_mm":"35",
                  "precipitacion_7d_mm":"100", "pendiente_grados":"30",
                  "elevacion_m":"2500", "humedad_pct":"60"}
        for key, value in values.items():
            page.locator(f'input[name="{key}"]').fill(value)
        with page.expect_response(lambda res: res.url.endswith("/predecir") and res.request.method=="POST") as prediction:
            page.locator('button[type="submit"]').click()
        assert prediction.value.status == 200
        expect(page.get_by_role("heading", name="Predicción Actual")).to_be_visible()
        page.screenshot(path=str(output/"01-dashboard.png"),full_page=True)
        page.get_by_text("Resultados", exact=True).first.click()
        expect(page.get_by_role("heading", name="Qué tan bien distingue eventos el modelo")).to_be_visible(timeout=30000)
        expect(page.locator("#confusion-title")).to_be_visible()
        expect(page.locator(".results-chart path.recharts-rectangle").first).to_be_visible()
        page.screenshot(path=str(output/"02-resultados.png"),full_page=True)
        page.get_by_text("IA / K-Means", exact=True).first.click()
        page.wait_for_load_state("networkidle")
        page.screenshot(path=str(output/"03-segmentacion.png"),full_page=True)
        page.get_by_text("Configuración", exact=True).first.click()
        expect(page.get_by_role("heading", name="Configuración")).to_be_visible()
        page.screenshot(path=str(output/"04-configuracion.png"),full_page=True)
        views = (
            ("Dashboard", "Monitoreo de Deslizamientos"),
            ("Resultados", "Qué tan bien distingue eventos el modelo"),
            ("IA / K-Means", "Segmentación K-Means"),
            ("Mapa de Zonas", "Mapa de Zonas de Riesgo"),
            ("Historial", "Historial de Evaluaciones"),
            ("Configuración", "Configuración"),
        )
        for width, height in ((1920, 1080), (1440, 900), (1366, 768), (768, 1024), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            for menu, heading in views:
                page.locator(".sidebar-nav").get_by_text(menu, exact=True).click()
                expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible(timeout=30000)
                if menu == "Mapa de Zonas":
                    page.get_by_text("Cochabamba", exact=True).first.click()
                    expect(page.get_by_role("button", name="Evaluar Cochabamba en el Dashboard")).to_be_visible()
                if menu == "IA / K-Means":
                    expect(page.locator(".segment-card")).to_have_count(4)
                if menu == "Historial":
                    expect(page.get_by_role("button", name="Exportar CSV")).to_be_visible()
                assert page.evaluate(
                    "Math.max(document.documentElement.scrollWidth, document.body.scrollWidth) <= window.innerWidth"
                ), f"{menu}: {width}x{height}"
                if width == 390:
                    filename = {
                        "Dashboard": "05-dashboard-movil.png", "Resultados": "06-resultados-movil.png",
                        "Mapa de Zonas": "07-mapa-movil.png", "Historial": "08-historial-movil.png",
                        "Configuración": "09-configuracion-movil.png",
                    }.get(menu)
                    if filename:
                        page.screenshot(path=str(output/filename), full_page=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
